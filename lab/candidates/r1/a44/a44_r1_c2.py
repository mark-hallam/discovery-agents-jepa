# IDEA: I-JEPA-style asymmetric objective: a heavily masked context view (6-10 of 16 patches dropped) plus its patch-keep mask (like mask tokens) is fed to the predictor, which must predict the embedding of the clean, unmasked (shifted) image; since the clean-view embedding is exactly what is probed, the training target matches test-time encoding and the predictor does the inpainting in latent space.
# TAGS: objective, predictor, masking, target-encoder
import time, math, numpy as np, torch, torch.nn as nn, torch.nn.functional as F

EMB_DIM = 16

def sigreg(z, n_dirs=64, n_t=17):
    # Epps-Pulley statistic of random 1-D projections against N(0,1)
    D = z.shape[1]
    A = torch.randn(D, n_dirs, device=z.device); A = A / A.norm(dim=0, keepdim=True)
    p = z @ A                                     # (N, n_dirs)
    t = torch.linspace(-5, 5, n_t, device=z.device)
    pt = p.unsqueeze(-1) * t                      # (N, n_dirs, n_t)
    re = torch.cos(pt).mean(0); im = torch.sin(pt).mean(0)
    target = torch.exp(-0.5 * t ** 2)
    err = (re - target) ** 2 + im ** 2
    w = torch.exp(-0.5 * t ** 2)
    return torch.trapezoid(err * w, t, dim=-1).mean() * z.shape[0]

_AR = torch.arange(8)

def make_view(x, gen, drop_lo=4, drop_hi=4, shift=True):
    # Vectorised: per-sample random shift (up to 1 px) and per-sample drop of k in [drop_lo, drop_hi] of 16 2x2 patches.
    B = x.shape[0]
    img = x.view(B, 8, 8)
    if shift:
        pad = F.pad(img, (1, 1, 1, 1))
        d = torch.randint(0, 3, (B, 2), generator=gen)
        rows = d[:, 0:1] + _AR; cols = d[:, 1:2] + _AR
        img = pad[torch.arange(B)[:, None, None], rows[:, :, None], cols[:, None, :]]
    k = torch.randint(drop_lo, drop_hi + 1, (B, 1), generator=gen)
    ranks = torch.rand(B, 16, generator=gen).argsort(1).argsort(1)
    keep = (ranks >= k).float()
    mask = keep.view(B, 4, 4).repeat_interleave(2, 1).repeat_interleave(2, 2)
    img = img * mask
    return torch.cat([img.reshape(B, 64), mask.reshape(B, 64)], 1), keep

def lr_at(frac, base):
    warm = 0.05
    if frac < warm: return base * frac / warm
    return base * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(1.0, (frac - warm) / (1 - warm)))))

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
    def forward(self, v): return self.net(v)

class Predictor(nn.Module):
    # conditioned on which patches the context is missing (16-d keep vector)
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(EMB_DIM + 16, 128), nn.GELU(), nn.Linear(128, 128), nn.GELU(), nn.Linear(128, EMB_DIM))
    def forward(self, z, keep): return self.net(torch.cat([z, keep], 1))

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); pred = Predictor()
    base_lr = 1e-3
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=base_lr, weight_decay=1e-4)
    Xt = torch.from_numpy(np.ascontiguousarray(X, dtype=np.float32)); lam = 0.05; t0 = time.time()
    B, C = 256, 2; budget = time_budget_s * 0.85
    while True:
        el = time.time() - t0
        if el > budget: break
        for g in opt.param_groups: g['lr'] = lr_at(el / budget, base_lr)
        b = Xt[torch.randint(0, len(Xt), (B,), generator=gen)]
        tgt_v, _ = make_view(b, gen, 0, 0)              # clean (shifted) target view
        ctx = [make_view(b, gen, 6, 10) for _ in range(C)]
        zt = enc(tgt_v)
        zc = enc(torch.cat([c[0] for c in ctx], 0))
        keeps = torch.cat([c[1] for c in ctx], 0)
        p = pred(zc, keeps)
        loss_pred = F.mse_loss(p, zt.repeat(C, 1))
        reg = (sigreg(zt) + sigreg(zc)) / 2
        loss = (1 - lam) * loss_pred + lam * reg
        opt.zero_grad(); loss.backward(); opt.step()
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32))
            v = torch.cat([x, torch.ones_like(x)], 1)
            return enc(v).numpy()
    return encode
