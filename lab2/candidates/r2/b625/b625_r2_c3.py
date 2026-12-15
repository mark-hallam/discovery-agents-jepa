# IDEA: Perturbation-theory encoder z = W x + g(x) (linear map plus a zero-initialised, heavily weight-decayed MLP correction) with a linear predictor, trained against the coding-rate term instead of SIGReg. With a near-linear map, prediction loss minus logdet(I + Cov/eps^2) is a CCA-like generalised eigenproblem that ranks pixel directions by how well they survive masking and shift; the small correction adds only the nonlinearity that the JEPA loss pays for, so 1,300 images cannot be overfit.
# TAGS: architecture, predictor, regularizer
import time, math, numpy as np, torch, torch.nn as nn, torch.nn.functional as F

EMB_DIM = 16

def sigreg(z, n_dirs=64, n_t=17):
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

_AR = torch.arange(8)

def shift_imgs(x, dx, dy):
    # x: (B,64); dx, dy: (B,) ints in {0,1,2} (1 = no shift). Per-sample shift by up to 1 pixel.
    B = x.shape[0]
    img = F.pad(x.view(B, 8, 8), (1, 1, 1, 1))
    rows = (dy[:, None] + _AR)[:, :, None].expand(B, 8, 8)
    cols = (dx[:, None] + _AR)[:, None, :].expand(B, 8, 8)
    return img[torch.arange(B)[:, None, None], rows, cols]

def make_view(x, gen, n_drop=4):
    # Vectorised: per-sample random shift, then drop n_drop of 16 2x2 patches.
    B = x.shape[0]
    dx = torch.randint(0, 3, (B,), generator=gen); dy = torch.randint(0, 3, (B,), generator=gen)
    img = shift_imgs(x, dx, dy)
    rank = torch.rand(B, 16, generator=gen).argsort(1).argsort(1)
    keep = (rank >= n_drop).float()
    mask = keep.view(B, 4, 4).repeat_interleave(2, 1).repeat_interleave(2, 2)
    img = img * mask
    return torch.cat([img.reshape(B, 64), mask.reshape(B, 64)], 1)

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
    def forward(self, v): return self.net(v)

def set_lr(opt, frac, base=1e-3):
    lr = base * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(1.0, frac))))
    for g in opt.param_groups: g['lr'] = lr

MU, EPS2 = 1.0, 0.25

def coding_rate(z):
    zc = z - z.mean(0, keepdim=True)
    C = zc.T @ zc / z.shape[0]
    return 0.5 * torch.logdet(torch.eye(z.shape[1]) + C / EPS2)

def sqerr(p, t):
    return (p - t).pow(2).sum(1).mean()

def clean_view(x):
    return torch.cat([x, torch.ones_like(x)], 1)

def make_view_r(x, gen, lo, hi):
    # per-sample random shift, then drop a per-sample random number (lo..hi) of the 16 2x2 patches
    B = x.shape[0]
    dx = torch.randint(0, 3, (B,), generator=gen); dy = torch.randint(0, 3, (B,), generator=gen)
    img = shift_imgs(x, dx, dy)
    rank = torch.rand(B, 16, generator=gen).argsort(1).argsort(1)
    nd = torch.randint(lo, hi + 1, (B, 1), generator=gen)
    keep = (rank >= nd).float()
    mask = keep.view(B, 4, 4).repeat_interleave(2, 1).repeat_interleave(2, 2)
    img = img * mask
    return torch.cat([img.reshape(B, 64), mask.reshape(B, 64)], 1)

def finish(enc):
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(np.asarray(Xnp).astype(np.float32))
            return enc(clean_view(x)).numpy()
    return encode

class PertEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = nn.Linear(64, EMB_DIM)                          # zeroth order: linear in the (masked) pixels
        self.res = nn.Sequential(nn.Linear(128, 128), nn.GELU(), nn.Linear(128, EMB_DIM))
        nn.init.zeros_(self.res[2].weight); nn.init.zeros_(self.res[2].bias)   # correction starts at 0
    def forward(self, v): return self.lin(v[:, :64]) + self.res(v)

def set_lr_w(opt, frac, base=2e-3, warm=0.03):
    lr = base * frac / warm if frac < warm else base * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(1.0, frac))))
    for g in opt.param_groups: g['lr'] = lr

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    t0 = time.time(); torch.set_num_threads(1)
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = PertEncoder(); pred = nn.Linear(EMB_DIM, EMB_DIM)
    opt = torch.optim.AdamW([
        {'params': enc.lin.parameters(), 'weight_decay': 1e-4},
        {'params': enc.res.parameters(), 'weight_decay': 5e-2},
        {'params': pred.parameters(), 'weight_decay': 1e-4}], lr=2e-3)
    params = list(enc.parameters()) + list(pred.parameters())
    Xt = torch.from_numpy(X.astype(np.float32)); T = time_budget_s * 0.85
    mu = Xt.mean(0, keepdim=True)
    with torch.no_grad(): enc.lin.bias.copy_(-(mu @ enc.lin.weight.T).squeeze(0))   # centre the linear path
    while True:
        el = time.time() - t0
        if el >= T: break
        set_lr_w(opt, el / T)
        b = Xt[torch.randint(0, len(Xt), (256,), generator=gen)]
        za, zb = enc(make_view_r(b, gen, 4, 4)), enc(make_view_r(b, gen, 4, 4))
        loss_pred = 0.5 * (sqerr(pred(za), zb) + sqerr(pred(zb), za))
        loss = loss_pred - MU * 0.5 * (coding_rate(za) + coding_rate(zb))
        if not torch.isfinite(loss): break
        opt.zero_grad(); loss.backward()
        nn.utils.clip_grad_norm_(params, 5.0)
        opt.step()
    return finish(enc)
