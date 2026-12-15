# IDEA: Second formulation of the JEPA objective: for Gaussian latents, maximising the information one view's latent carries about the other's equals I = 1/2 logdet Cov(z_b) - 1/2 logdet Cov(z_b - pred(z_a)). So replace MSE + SIGReg by this logdet form on batch-standardised latents: it is scale-free, needs no separate anti-collapse term (collapse makes logdet Corr -> -inf), and scores each direction by log(1/(1-rho^2)) instead of letting the few most-variant dims dominate the MSE.
# TAGS: objective, regularizer, predictor
import time, math, numpy as np, torch, torch.nn as nn, torch.nn.functional as F

EMB_DIM = 16

def sigreg(z, n_dirs=64, n_t=17):
    # Epps-Pulley statistic of random 1-D projections against N(0,1) (kept for reference, unused)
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

_AR = torch.arange(8)

def shift_imgs(x, dx, dy):
    B = x.shape[0]
    img = F.pad(x.view(B, 8, 8), (1, 1, 1, 1))
    rows = (dy[:, None] + _AR)[:, :, None].expand(B, 8, 8)
    cols = (dx[:, None] + _AR)[:, None, :].expand(B, 8, 8)
    return img[torch.arange(B)[:, None, None], rows, cols]

def make_view(x, gen, n_drop=4):
    # Vectorised: per-sample random shift by up to 1 pixel, then drop n_drop (int or (lo,hi)) of 16 2x2 patches.
    B = x.shape[0]
    dx = torch.randint(0, 3, (B,), generator=gen); dy = torch.randint(0, 3, (B,), generator=gen)
    img = shift_imgs(x, dx, dy)
    rank = torch.rand(B, 16, generator=gen).argsort(1).argsort(1)
    nd = n_drop if isinstance(n_drop, int) else torch.randint(n_drop[0], n_drop[1] + 1, (B, 1), generator=gen)
    keep = (rank >= nd).float()
    mask = keep.view(B, 4, 4).repeat_interleave(2, 1).repeat_interleave(2, 2)
    img = img * mask
    return torch.cat([img.reshape(B, 64), mask.reshape(B, 64)], 1)

def clean_view(x):
    return torch.cat([x, torch.ones_like(x)], 1)

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
    def forward(self, v): return self.net(v)

def set_lr(opt, frac, base=1e-3):
    lr = base * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(1.0, frac))))
    for g in opt.param_groups: g['lr'] = lr

def make_encode(enc):
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(np.asarray(Xnp).astype(np.float32))
            return enc(clean_view(x)).numpy()
    return encode

MU, EPS2 = 1.0, 0.25

def coding_rate(z):
    zc = z - z.mean(0, keepdim=True)
    C = zc.T @ zc / z.shape[0]
    return 0.5 * torch.logdet(torch.eye(z.shape[1]) + C / EPS2)

def sqerr(a, b):
    return (a - b).pow(2).sum(1).mean()

R_EPS = 1e-2

def standardise(z):
    return (z - z.mean(0, keepdim=True)) / (z.std(0, keepdim=True) + 1e-3)

def logdet_cov(r):
    rc = r - r.mean(0, keepdim=True)
    C = rc.T @ rc / r.shape[0]
    return torch.logdet(C + R_EPS * torch.eye(r.shape[1]))

def gaussian_mi_loss(za, zb, pred):
    # negative Gaussian MI estimate, both directions; za, zb standardised (unit variance per dim)
    sa, sb = standardise(za), standardise(zb)
    l = 0.0
    for s_in, s_out in ((sa, sb), (sb, sa)):
        r = pred(s_in) - s_out
        l = l + 0.5 * (logdet_cov(r) - logdet_cov(s_out))
    # small MSE anchor keeps the predictor output on the target's scale (the logdet ignores the residual's mean)
    l = l + 0.1 * (sqerr(pred(sa), sb) + sqerr(pred(sb), sa)) / EMB_DIM
    return l

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); pred = nn.Sequential(nn.Linear(EMB_DIM, 64), nn.GELU(), nn.Linear(64, EMB_DIM))
    params = list(enc.parameters()) + list(pred.parameters())
    opt = torch.optim.AdamW(params, lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(np.asarray(X, dtype=np.float32)); t0 = time.time(); T = time_budget_s * 0.82
    while True:
        el = time.time() - t0
        if el >= T: break
        set_lr(opt, el / T)
        b = Xt[torch.randint(0, len(Xt), (256,), generator=gen)]
        za, zb = enc(make_view(b, gen)), enc(make_view(b, gen))
        zc = enc(clean_view(b))
        loss = gaussian_mi_loss(za, zb, pred)
        # the probe encodes clean images: keep them in the same information-sharing geometry (clean <- view)
        sc = standardise(zc); r = pred(standardise(za)) - sc
        loss = loss + 0.25 * (logdet_cov(r) - logdet_cov(sc))
        if not torch.isfinite(loss): break
        opt.zero_grad(); loss.backward()
        nn.utils.clip_grad_norm_(params, 5.0)
        opt.step()
    return make_encode(enc)
