# IDEA: Mean-shift / consensus-dynamics target (DeGroot opinion averaging, mean-shift mode seeking). A heavily masked, shifted context must predict both its own clean-image latent and the similarity-weighted MEAN latent of its k latent neighbours (stop-grad memory bank of clean latents, refreshed often), and clean latents are pulled toward that neighbourhood mean; SIGReg spreads the modes, so the embedding settles into tight, well-separated digit modes rather than a smooth Gaussian.
# TAGS: objective, data-use, target-encoder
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
    if isinstance(n_drop, tuple):
        n_drop = torch.randint(n_drop[0], n_drop[1] + 1, (B, 1), generator=gen)
    keep = (rank >= n_drop).float()
    return keep.view(B, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3).reshape(B, 64)

def view(img, mask):
    return torch.cat([img * mask, mask], 1)

def set_lr(opt, base, frac):
    lr = base * min(1.0, frac / 0.03 + 0.02) * (0.5 * (1 + math.cos(math.pi * min(frac, 1.0))) * 0.98 + 0.02)
    for g in opt.param_groups: g['lr'] = lr

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
    def forward(self, v): return self.net(v)

def clean(x):
    return torch.cat([x, torch.ones_like(x)], 1)

def make_encode(enc):
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32))
            return enc(clean(x)).numpy()
    return encode

def neighbour_means(enc, Xt, k, tau=0.1):
    # stop-grad memory bank of clean latents and each image's softmax-weighted kNN mean in that bank
    with torch.no_grad():
        bank = enc(clean(Xt))
        zn = F.normalize(bank - bank.mean(0), dim=1)
        s = zn @ zn.T; s.fill_diagonal_(-2)
        v, idx = s.topk(k, 1)
        w = torch.softmax(v / tau, 1)
        return (w.unsqueeze(-1) * bank[idx]).sum(1)

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    t0 = time.time()
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); pred = nn.Sequential(nn.Linear(EMB_DIM, 64), nn.GELU(), nn.Linear(64, EMB_DIM))
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X); N = len(Xt); lam = 0.05; T = time_budget_s * 0.82; B = 256
    M = None; step = 0; ones = torch.ones(B, 64)
    while True:
        frac = (time.time() - t0) / T
        if frac >= 1: break
        set_lr(opt, 1e-3, frac)
        a = 0.0 if frac < 0.2 else min(1.0, (frac - 0.2) / 0.2)   # ramp the consensus pull in after warm-up
        if a > 0 and (M is None or step % 10 == 0):
            M = neighbour_means(enc, Xt, 8)
        i = torch.randint(0, N, (B,), generator=gen)
        va = view(shift(Xt[i], gen), patch_mask(B, (4, 10), gen))   # context: shifted, 25-62% patches gone
        vb = view(shift(Xt[i], gen), patch_mask(B, 4, gen))         # second light view
        vc = view(Xt[i], ones)                                      # clean = test-time input
        z = enc(torch.cat([va, vb, vc])); za, zb, zc = z[:B], z[B:2 * B], z[2 * B:]
        pa = pred(za)
        loss_pred = F.mse_loss(pa, zc) + 0.5 * F.mse_loss(pred(zb), za)
        if a > 0:
            m = M[i]
            loss_pred = loss_pred + a * (0.5 * F.mse_loss(pa, m) + 0.3 * F.mse_loss(zc, m))
        loss = (1 - lam) * loss_pred + lam * (0.5 * sigreg(zc) + 0.25 * sigreg(za) + 0.25 * sigreg(zb))
        opt.zero_grad(); loss.backward(); opt.step(); step += 1
    return make_encode(enc)
