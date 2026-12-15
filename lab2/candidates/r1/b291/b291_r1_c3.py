# IDEA: Bottleneck-then-expand: the encoder ends in a 16-d batch-normalised bottleneck (the embedding), but latent prediction and SIGReg are applied in a 64-d projected space, so the isotropic-Gaussian pressure and invariance loss do not directly strip information from the 16 probed dimensions.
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

def make_view(x, gen, n_drop=4):
    # x: (B, 64). Random shift by up to 1 pixel, then drop n_drop of 16 2x2 patches (vectorised).
    B = x.shape[0]
    img = F.pad(x.view(B, 1, 8, 8), (1, 1, 1, 1))
    dx, dy = torch.randint(0, 3, (2,), generator=gen).tolist()
    img = img[:, :, dy:dy + 8, dx:dx + 8]
    rank = torch.rand(B, 16, generator=gen).argsort(1).argsort(1)
    keep = (rank >= n_drop).float()
    mask = keep.view(B, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3)
    img = img * mask
    return torch.cat([img.reshape(B, 64), mask.reshape(B, 64)], 1)

def clean_view(x):
    return torch.cat([x, torch.ones_like(x)], 1)

def set_lr(opt, frac, base=1e-3):
    # short warm-up then cosine decay, driven by elapsed fraction of the time budget
    lr = base * min(1.0, frac / 0.03) * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(frac, 1.0))))
    for g in opt.param_groups: g['lr'] = lr

PROJ_DIM = 64

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
        self.bn = nn.BatchNorm1d(EMB_DIM, affine=False)   # learned-encoder output is unit-scale per dim
    def forward(self, v): return self.bn(self.net(v))

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder()
    proj = nn.Sequential(nn.Linear(EMB_DIM, 128), nn.GELU(), nn.Linear(128, PROJ_DIM))
    pred = nn.Sequential(nn.Linear(PROJ_DIM, 128), nn.GELU(), nn.Linear(128, PROJ_DIM))
    params = list(enc.parameters()) + list(proj.parameters()) + list(pred.parameters())
    opt = torch.optim.AdamW(params, lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X); lam = 0.05; t0 = time.time(); T = time_budget_s * 0.85
    while True:
        frac = (time.time() - t0) / T
        if frac >= 1.0: break
        set_lr(opt, frac)
        b = Xt[torch.randint(0, len(Xt), (256,), generator=gen)]
        pa, pb = proj(enc(make_view(b, gen))), proj(enc(make_view(b, gen)))
        loss_pred = F.mse_loss(pred(pa), pb) + F.mse_loss(pred(pb), pa)
        loss = (1 - lam) * loss_pred + lam * (sigreg(pa, n_dirs=128) + sigreg(pb, n_dirs=128)) / 2
        opt.zero_grad(); loss.backward(); opt.step()
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32))
            return enc(clean_view(x)).numpy()
    return encode
