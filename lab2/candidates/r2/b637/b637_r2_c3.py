# IDEA: Drop the assumption that prediction error must be scored by MSE (a unimodal Gaussian likelihood, which only cares about matching conditional means). Score each prediction by whether it identifies its own clean target latent among the batch (an InfoNCE retrieval score from information retrieval, kept alongside MSE and SIGReg), so the latent must make individual images, and hence their fine shape, discriminable; masked shifted views predict the CLEAN image latent used by the probe.
# TAGS: objective, predictor, views
import time, math, numpy as np, torch, torch.nn as nn, torch.nn.functional as F

EMB_DIM = 16

def sigreg(z, n_dirs=32, n_t=17):
    # Epps-Pulley statistic of random 1-D projections against N(0,1)
    D = z.shape[1]
    A = torch.randn(D, n_dirs, device=z.device); A = A / A.norm(dim=0, keepdim=True)
    p = z @ A
    t = torch.linspace(-5, 5, n_t, device=z.device)
    pt = p.unsqueeze(-1) * t
    re = torch.cos(pt).mean(0); im = torch.sin(pt).mean(0)
    target = torch.exp(-0.5 * t ** 2)
    err = (re - target) ** 2 + im ** 2
    w = torch.exp(-0.5 * t ** 2)
    return torch.trapezoid(err * w, t, dim=-1).mean() * z.shape[0]

_R = torch.arange(8).view(8, 1).expand(8, 8).reshape(1, 64)
_C = torch.arange(8).view(1, 8).expand(8, 8).reshape(1, 64)

def shift(x, gen):
    # per-sample random shift by up to 1 pixel (zero padded). x: (B,64)
    B = x.shape[0]
    p = F.pad(x.view(B, 1, 8, 8), (1, 1, 1, 1)).reshape(B, 100)
    d = torch.randint(0, 3, (B, 2), generator=gen)
    return p.gather(1, (d[:, :1] + _R) * 10 + d[:, 1:] + _C)

def patch_mask(B, n_drop, gen):
    # (B,64) mask with n_drop (int or (lo,hi)) of the 16 2x2 patches zeroed
    rank = torch.rand(B, 16, generator=gen).argsort(1).argsort(1)
    nd = torch.randint(n_drop[0], n_drop[1] + 1, (B, 1), generator=gen) if isinstance(n_drop, tuple) else n_drop
    keep = (rank >= nd).float()
    return keep.view(B, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3).reshape(B, 64)

def view(img, mask):
    return torch.cat([img * mask, mask], 1)

def clean(x):
    return torch.cat([x, torch.ones_like(x)], 1)

def set_lr(opt, base, frac):
    lr = base * min(1.0, frac / 0.03 + 0.02) * (0.5 * (1 + math.cos(math.pi * min(frac, 1.0))) * 0.98 + 0.02)
    for g in opt.param_groups: g['lr'] = lr

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
    def forward(self, v): return self.net(v)

def nce(p, t, tau=0.15):
    # predicted latents p must retrieve their own target t among the batch (both directions)
    p = F.normalize(p - t.mean(0).detach(), dim=1); t = F.normalize(t - t.mean(0).detach(), dim=1)
    logits = p @ t.T / tau
    lab = torch.arange(p.shape[0])
    return 0.5 * (F.cross_entropy(logits, lab) + F.cross_entropy(logits.T, lab))

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    t0 = time.time()
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); pred = nn.Sequential(nn.Linear(EMB_DIM, 64), nn.GELU(), nn.Linear(64, EMB_DIM))
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X); N = len(Xt); lam = 0.05; T = time_budget_s * 0.85; B = 256; mu = 0.3
    while True:
        frac = (time.time() - t0) / T
        if frac >= 1: break
        set_lr(opt, 1e-3, frac)
        b = Xt[torch.randint(0, N, (B,), generator=gen)]
        va = view(shift(b, gen), patch_mask(B, (2, 8), gen))
        vb = view(shift(b, gen), patch_mask(B, (4, 10), gen))
        vc = clean(b)
        z = enc(torch.cat([va, vb, vc])); za, zb, zc = z[:B], z[B:2 * B], z[2 * B:]
        pa, pb = pred(za), pred(zb)
        loss_pred = F.mse_loss(pa, zc) + F.mse_loss(pb, zc) + 0.5 * (F.mse_loss(pa, zb) + F.mse_loss(pb, za)) / 2
        loss_rank = (nce(pa, zc) + nce(pb, zc)) / 2
        loss = (1 - lam) * (loss_pred + mu * loss_rank) + lam * (0.6 * sigreg(zc) + 0.2 * sigreg(za) + 0.2 * sigreg(zb))
        opt.zero_grad(); loss.backward(); opt.step()
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32))
            return enc(clean(x)).numpy()
    return encode
