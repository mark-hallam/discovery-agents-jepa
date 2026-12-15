# IDEA: Perturbation-theory encoder z = W x + g(v) (linear map plus a zero-initialised, heavily weight-decayed MLP correction) with a linear predictor, trained against the coding-rate anti-collapse term instead of SIGReg. With a linear core and linear predictor the coding-rate JEPA is a learned canonical-correlation analysis across augmented views: it keeps the 16 directions that survive masking and shifting (PCA keeps the 16 of largest pixel variance, nuisance included), and the correction adds only nonlinearity the loss pays for.
# TAGS: architecture, predictor, regularizer
import time, math, numpy as np, torch, torch.nn as nn, torch.nn.functional as F

EMB_DIM = 16

def sigreg(z, n_dirs=64, n_t=17):
    # Epps-Pulley statistic of random 1-D projections against N(0,1) (kept for reference; unused)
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
    return img[torch.arange(B)[:, None, None], rows, cols].reshape(B, 64)

def make_view(x, gen, n_drop=4):
    # Vectorised: per-sample random shift by up to 1 px, then drop n_drop (int or (lo,hi)) of 16 2x2 patches.
    B = x.shape[0]
    dx = torch.randint(0, 3, (B,), generator=gen); dy = torch.randint(0, 3, (B,), generator=gen)
    img = shift_imgs(x, dx, dy)
    rank = torch.rand(B, 16, generator=gen).argsort(1).argsort(1)
    nd = n_drop if isinstance(n_drop, int) else torch.randint(n_drop[0], n_drop[1] + 1, (B, 1), generator=gen)
    keep = (rank >= nd).float()
    mask = keep.view(B, 4, 4).repeat_interleave(2, 1).repeat_interleave(2, 2).reshape(B, 64)
    return torch.cat([img * mask, mask], 1)

def clean_view(x):
    return torch.cat([x, torch.ones_like(x)], 1)

def set_lr(opt, frac, base=1e-3):
    lr = base * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(1.0, frac))))
    for g in opt.param_groups: g['lr'] = lr

MU, EPS2 = 1.0, 0.25

def coding_rate(z, eps2=EPS2):
    # rate-distortion coding rate 1/2 logdet(I + Cov/eps^2): anti-collapse with no Gaussian shape constraint
    zc = z - z.mean(0, keepdim=True)
    C = zc.T @ zc / z.shape[0]
    return 0.5 * torch.logdet(torch.eye(z.shape[1]) + C / eps2)

def sqerr(a, b):
    return (a - b).pow(2).sum(1).mean()

def make_encode(enc):
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32))
            return enc(clean_view(x)).numpy()
    return encode

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = nn.Linear(64, EMB_DIM)                         # zeroth order: linear in the (masked) pixels
        self.res = nn.Sequential(nn.Linear(128, 192), nn.GELU(), nn.Linear(192, EMB_DIM))
        nn.init.zeros_(self.res[2].weight); nn.init.zeros_(self.res[2].bias)   # correction starts at 0
    def forward(self, v): return self.lin(v[:, :64]) + self.res(v)

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); pred = nn.Linear(EMB_DIM, EMB_DIM)
    opt = torch.optim.AdamW([
        {'params': enc.lin.parameters(), 'weight_decay': 1e-4},
        {'params': enc.res.parameters(), 'weight_decay': 3e-2},
        {'params': pred.parameters(), 'weight_decay': 1e-4}], lr=2e-3)
    params = list(enc.parameters()) + list(pred.parameters())
    Xt = torch.from_numpy(X.astype(np.float32)); t0 = time.time(); T = time_budget_s * 0.85
    with torch.no_grad():
        enc.lin.bias.copy_(-(Xt.mean(0, keepdim=True) @ enc.lin.weight.T).squeeze(0))   # centre the linear path
    while True:
        el = time.time() - t0
        if el >= T: break
        set_lr(opt, el / T, base=2e-3)
        b = Xt[torch.randint(0, len(Xt), (256,), generator=gen)]
        za, zb = enc(make_view(b, gen)), enc(make_view(b, gen))
        zc = enc(clean_view(b))
        loss_pred = 0.5 * (sqerr(pred(za), zb) + sqerr(pred(zb), za)) + 0.25 * sqerr(pred(za), zc)
        loss = loss_pred - MU * (coding_rate(za) + coding_rate(zb) + coding_rate(zc)) / 3
        if not torch.isfinite(loss): break
        opt.zero_grad(); loss.backward()
        nn.utils.clip_grad_norm_(params, 5.0)
        opt.step()
    return make_encode(enc)
