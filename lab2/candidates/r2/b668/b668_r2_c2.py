# IDEA: Assumption questioned: that anti-collapse should push embeddings toward an isotropic GAUSSIAN. Ten digit classes form a multimodal, clustered distribution, and SIGReg penalises exactly that non-Gaussianity a 10-shot linear probe needs. Here SIGReg is replaced by a VICReg-style variance hinge plus covariance decorrelation (whitening-free, shape-agnostic), on the clean-target JEPA (masked/shifted contexts predict the clean image's embedding).
# TAGS: regularizer, objective, views
import time, math, copy, numpy as np, torch, torch.nn as nn, torch.nn.functional as F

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

def shift_imgs(x, gen, max_shift=1):
    # per-sample random shift by up to max_shift pixels (vectorised)
    B = x.shape[0]; m = max_shift
    img = F.pad(x.view(B, 8, 8), (m, m, m, m))
    d = torch.randint(0, 2 * m + 1, (B, 2), generator=gen)
    ar = torch.arange(8)
    rows = (d[:, 1:2] + ar).view(B, 8, 1).expand(B, 8, 8)
    cols = (d[:, 0:1] + ar).view(B, 1, 8).expand(B, 8, 8)
    return img[torch.arange(B).view(B, 1, 1), rows, cols]

def patch_keep(B, n_drop, gen):
    # (B,16) 0/1 keep map with n_drop ((B,) tensor) of the 16 2x2 patches dropped
    rank = torch.rand(B, 16, generator=gen).argsort(1).argsort(1)
    return (rank >= n_drop.view(B, 1)).float()

def up(keep):
    B = keep.shape[0]
    return keep.view(B, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3).reshape(B, 64)

def pack(img, mask):
    return torch.cat([img.reshape(-1, 64) * mask, mask], 1)

def context(b, gen):
    # shifted view with 3-8 of 16 patches dropped
    B = b.shape[0]
    img = shift_imgs(b, gen)
    nd = torch.randint(3, 9, (B,), generator=gen)
    return pack(img, up(patch_keep(B, nd, gen)))

def set_lr(opt, frac, base=1e-3):
    lr = base * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(frac, 1.0))))
    for g in opt.param_groups: g['lr'] = lr

def var_cov(z):
    # prevents collapse (per-dim std >= 1) and redundancy (off-diagonal covariance -> 0)
    # without constraining the marginal SHAPE, so clustered/multimodal embeddings are allowed
    z = z - z.mean(0)
    std = torch.sqrt(z.var(0) + 1e-4)
    v = F.relu(1.0 - std).mean()
    c = (z.T @ z) / (z.shape[0] - 1)
    off = c - torch.diag(torch.diag(c))
    return v, (off ** 2).sum() / z.shape[1]

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
    def forward(self, v): return self.net(v)

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    t_start = time.time()  # count setup time against the budget too
    torch.set_num_threads(1)
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); pred = nn.Sequential(nn.Linear(EMB_DIM, 64), nn.GELU(), nn.Linear(64, EMB_DIM))
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X); t0 = time.time(); B = 256; lim = time_budget_s * 0.85 - (time.time() - t_start)
    ones = torch.ones(B, 64)
    w_pred, w_var, w_cov = 1.0, 1.0, 0.04       # VICReg ratios (25:25:1)
    while True:
        el = time.time() - t0
        if el >= lim: break
        set_lr(opt, el / lim)
        b = Xt[torch.randint(0, len(Xt), (B,), generator=gen)]
        zc = enc(pack(b, ones))                      # clean target (probe-time input)
        ctx = [enc(context(b, gen)) for _ in range(2)]
        loss_pred = sum(F.mse_loss(pred(z), zc) for z in ctx) / 2
        reg = 0.0
        for z, w in ((zc, 1.0), (ctx[0], 0.5), (ctx[1], 0.5)):
            v, c = var_cov(z); reg = reg + w * (w_var * v + w_cov * c)
        loss = w_pred * loss_pred + reg / 2
        opt.zero_grad(); loss.backward(); opt.step()
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32))
            return enc(torch.cat([x, torch.ones_like(x)], 1)).numpy()
    return encode
