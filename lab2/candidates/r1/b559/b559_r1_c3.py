# IDEA: Question the assumption that the 16-d probed embedding itself must be an isotropic Gaussian. Put the JEPA prediction and SIGReg in a 64-d expander space (projector idea from contrastive learning); the 16-d embedding is a batch-normalised bottleneck feeding it, free to form clusters. encode() returns the bottleneck averaged over the 9 one-pixel shifts (test-time ensembling of the learned invariance).
# TAGS: architecture, regularizer, objective, views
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

def make_view(x, gen, max_drop=6, shift=True):
    # Vectorised: per-sample shift by up to 1 pixel, then drop 0..max_drop of 16 2x2 patches (per sample).
    B = x.shape[0]
    img = x.view(B, 8, 8)
    if shift:
        pad = F.pad(img, (1, 1, 1, 1))
        dy = torch.randint(0, 3, (B,), generator=gen); dx = torch.randint(0, 3, (B,), generator=gen)
        ar = torch.arange(8)
        ys = (dy[:, None] + ar)[:, :, None]; xs = (dx[:, None] + ar)[:, None, :]
        img = pad[torch.arange(B)[:, None, None], ys, xs]
    rank = torch.rand(B, 16, generator=gen).argsort(1).argsort(1)
    n_drop = torch.randint(0, max_drop + 1, (B, 1), generator=gen)
    keep = (rank >= n_drop).float()
    mask = keep.view(B, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3).view(B, 8, 8)
    img = img * mask
    return torch.cat([img.reshape(B, 64), mask.reshape(B, 64)], 1)

def clean_view(x):
    return torch.cat([x, torch.ones_like(x)], 1)

def set_lr(opt, frac, base=2e-3, warm=0.03):
    lr = base * frac / warm if frac < warm else base * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(1.0, (frac - warm) / (1 - warm)))))
    for g in opt.param_groups: g['lr'] = lr

PROJ = 64

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
        self.bn = nn.BatchNorm1d(EMB_DIM, affine=False)       # keeps every bottleneck dim at unit variance (no dim can die)
    def forward(self, v): return self.bn(self.net(v))

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder()
    proj = nn.Sequential(nn.Linear(EMB_DIM, 128), nn.GELU(), nn.Linear(128, PROJ))
    pred = nn.Sequential(nn.Linear(PROJ, 128), nn.GELU(), nn.Linear(128, PROJ))
    params = list(enc.parameters()) + list(proj.parameters()) + list(pred.parameters())
    opt = torch.optim.AdamW(params, lr=2e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X.astype(np.float32)); lam = 0.05; t0 = time.time(); T = time_budget_s * 0.85
    while True:
        frac = (time.time() - t0) / T
        if frac >= 1: break
        set_lr(opt, frac)
        b = Xt[torch.randint(0, len(Xt), (256,), generator=gen)]
        ha, hb = enc(make_view(b, gen)), enc(make_view(b, gen))
        za, zb = proj(ha), proj(hb)
        loss_pred = F.mse_loss(pred(za), zb) + F.mse_loss(pred(zb), za)
        # light decorrelation of the bottleneck so its 16 dims are not redundant (BN already fixes variances)
        c = (ha.T @ ha) / ha.shape[0]; off = (c - torch.diag(torch.diag(c))).pow(2).sum() / EMB_DIM
        loss = (1 - lam) * loss_pred + lam * (sigreg(za, n_dirs=128) + sigreg(zb, n_dirs=128)) / 2 + 0.02 * off
        opt.zero_grad(); loss.backward(); opt.step()
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32)); B = x.shape[0]
            pad = F.pad(x.view(B, 8, 8), (1, 1, 1, 1)); out = 0
            for dy in range(3):
                for dx in range(3):
                    out = out + enc(clean_view(pad[:, dy:dy + 8, dx:dx + 8].reshape(B, 64)))
            return (out / 9).numpy()
    return encode
