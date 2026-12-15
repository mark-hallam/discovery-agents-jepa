# IDEA: Drop the assumption that the 16-d embedding itself must be an isotropic Gaussian. Prediction and SIGReg move to a 64-d expander output; the 16-d code is only batch-standardised, so it is free to form tight non-Gaussian clusters with whatever shape prediction favours, while the expander's Gaussianity still forbids collapse.
# TAGS: regularizer, architecture, objective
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

def shift(x, gen):
    # per-sample random shift by up to 1 pixel (vectorised). x: (B,64) -> (B,1,8,8)
    B = x.shape[0]
    img = F.pad(x.view(B, 1, 8, 8), (1, 1, 1, 1))
    patches = img.unfold(2, 8, 1).unfold(3, 8, 1).reshape(B, 9, 8, 8)   # 9 possible shifts
    k = torch.randint(0, 9, (B,), generator=gen)
    return patches[torch.arange(B), k].unsqueeze(1)

def mask_img(img, gen, n_drop=4):
    # drop n_drop (int or (B,) tensor) of 16 2x2 patches per sample (vectorised)
    B = img.shape[0]
    rank = torch.rand(B, 16, generator=gen).argsort(1).argsort(1)
    nd = n_drop if torch.is_tensor(n_drop) else torch.full((B,), n_drop)
    keep = (rank >= nd.unsqueeze(1)).float()
    mask = keep.view(B, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3)
    return torch.cat([(img * mask).reshape(B, 64), mask.reshape(B, 64)], 1)

def make_view(x, gen, n_drop=4):
    return mask_img(shift(x, gen), gen, n_drop)

def full(x):
    return torch.cat([x, torch.ones_like(x)], 1)

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
    def forward(self, v): return self.net(v)

def set_lr(opt, frac, base=1e-3):
    # time-based schedule: short warmup then cosine decay, so any budget is used fully
    lr = base * min(1.0, frac / 0.03) * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(frac, 1.0))))
    for g in opt.param_groups: g["lr"] = lr

PROJ = 64

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder()
    bn = nn.BatchNorm1d(EMB_DIM, affine=False, momentum=0.05)     # scale control only, no shape constraint
    exp = nn.Sequential(nn.Linear(EMB_DIM, 128), nn.GELU(), nn.Linear(128, PROJ))
    pred = nn.Sequential(nn.Linear(PROJ, 128), nn.GELU(), nn.Linear(128, PROJ))
    params = list(enc.parameters()) + list(exp.parameters()) + list(pred.parameters())
    opt = torch.optim.AdamW(params, lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X); lam = 0.05; t0 = time.time(); steps = 0; T = time_budget_s * 0.85
    while True:
        el = time.time() - t0
        if el >= T: break
        set_lr(opt, el / T)
        b = Xt[torch.randint(0, len(Xt), (256,), generator=gen)]
        ha, hb = bn(enc(make_view(b, gen))), bn(enc(make_view(b, gen)))
        za, zb = exp(ha), exp(hb)
        loss_pred = F.mse_loss(pred(za), zb) + F.mse_loss(pred(zb), za)
        loss = (1 - lam) * loss_pred + lam * (sigreg(za, n_dirs=128) + sigreg(zb, n_dirs=128)) / 2
        opt.zero_grad(); loss.backward(); opt.step(); steps += 1
    # calibrate the standardiser on clean, unmasked images (the test-time input distribution)
    enc.eval()
    with torch.no_grad():
        h = enc(full(Xt)); mu = h.mean(0, keepdim=True); sd = h.std(0, keepdim=True).clamp_min(1e-4)
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32))
            return ((enc(full(x)) - mu) / sd).numpy()
    return encode
