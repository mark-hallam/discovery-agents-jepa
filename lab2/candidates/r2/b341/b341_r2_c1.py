# IDEA: Questions the assumption that embeddings should be an isotropic GAUSSIAN (SIGReg): a 10-class digit embedding that is good for a few-shot probe is a multimodal cluster mixture, and Epps-Pulley matching of every 1-D projection to N(0,1) actively flattens clusters. Keep the clean-image target JEPA (masked/shifted contexts predict the clean embedding) but replace SIGReg with a second-moment-only anti-collapse term (per-dim std hinge + off-diagonal covariance penalty), so non-Gaussian cluster structure is allowed.
# TAGS: regularizer, objective, views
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

def vcreg(z):
    # anti-collapse using only second moments: std of each dim >= 1, decorrelated dims
    z = z - z.mean(0)
    std = torch.sqrt(z.var(0) + 1e-4)
    var_l = F.relu(1.0 - std).mean()
    C = (z.T @ z) / (z.shape[0] - 1)
    off = C - torch.diag(torch.diag(C))
    cov_l = (off ** 2).sum() / z.shape[1]
    return var_l, cov_l

def shift_imgs(x, gen, max_shift=1):
    # per-sample random shift by up to max_shift pixels (vectorised). Returns (B,8,8) and (B,2) offsets in [-1,1].
    B = x.shape[0]; m = max_shift
    img = F.pad(x.view(B, 8, 8), (m, m, m, m))
    d = torch.randint(0, 2 * m + 1, (B, 2), generator=gen)
    ar = torch.arange(8)
    rows = (d[:, 1:2] + ar).view(B, 8, 1).expand(B, 8, 8)
    cols = (d[:, 0:1] + ar).view(B, 1, 8).expand(B, 8, 8)
    out = img[torch.arange(B).view(B, 1, 1), rows, cols]
    return out, (d.float() - m) / max(m, 1)

def patch_keep(B, n_drop, gen):
    # (B,16) 0/1 keep map with n_drop (int or (B,) tensor) of the 16 2x2 patches dropped
    rank = torch.rand(B, 16, generator=gen).argsort(1).argsort(1)
    if not torch.is_tensor(n_drop): n_drop = torch.full((B,), n_drop)
    return (rank >= n_drop.view(B, 1)).float()

def up(keep):
    B = keep.shape[0]
    return keep.view(B, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3).reshape(B, 64)

def pack(img, mask):
    return torch.cat([img.reshape(-1, 64) * mask, mask], 1)

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
    def forward(self, v): return self.net(v)

def make_encode(enc):
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32))
            v = torch.cat([x, torch.ones_like(x)], 1)
            return enc(v).numpy()
    return encode

def set_lr(opt, frac, base=1e-3):
    lr = base * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(frac, 1.0))))
    for g in opt.param_groups: g['lr'] = lr

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    t0 = time.time()
    torch.set_num_threads(1)
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); pred = nn.Sequential(nn.Linear(EMB_DIM, 64), nn.GELU(), nn.Linear(64, EMB_DIM))
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X); lam = 0.05; B = 256; lim = time_budget_s * 0.85
    ones = torch.ones(B, 64)
    maxdt = 0.0
    while True:
        el = time.time() - t0
        if el + 2 * maxdt >= lim: break
        ts = time.time()
        set_lr(opt, el / lim)
        b = Xt[torch.randint(0, len(Xt), (B,), generator=gen)]
        # target: clean, unshifted, unmasked image = the probe-time input distribution
        zc = enc(pack(b, ones))
        # two context views: shifted, 3-8 of 16 patches dropped
        ctx = []
        for _ in range(2):
            img, _d = shift_imgs(b, gen)
            nd = torch.randint(3, 9, (B,), generator=gen)
            ctx.append(enc(pack(img, up(patch_keep(B, nd, gen)))))
        loss_pred = sum(F.mse_loss(pred(z), zc) for z in ctx) / 2
        v_c, c_c = vcreg(zc)
        v_a, c_a = vcreg(torch.cat(ctx, 0))
        loss = loss_pred + (v_c + 0.5 * v_a) + 0.04 * (c_c + 0.5 * c_a)
        opt.zero_grad(); loss.backward(); opt.step()
        maxdt = max(maxdt, time.time() - ts) if el > 0.05 * lim else maxdt
    return make_encode(enc)
