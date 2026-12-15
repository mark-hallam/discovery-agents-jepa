# IDEA: Assumption challenged: "the only nuisances are a 1-pixel shift and missing patches". Handwriting varies mostly by slant, rotation, size and stroke shear, which PCA cannot factor out. Contexts here are randomly rotated/scaled/sheared/translated (grid_sample) AND masked views that predict the latent of the CLEAN image, so the encoder learns deformation-invariant class content, on top of the best round-1 clean-target recipe.
# TAGS: views, data-use, masking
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

def shift_all(x):
    # all 9 one-pixel shifts of each image: (9, B, 64)
    B = x.shape[0]
    img = F.pad(x.view(B, 1, 8, 8), (1, 1, 1, 1))
    return F.unfold(img, 8).permute(2, 0, 1)

def shift(x, gen):
    B = x.shape[0]
    idx = torch.randint(0, 9, (B,), generator=gen)
    return shift_all(x)[idx, torch.arange(B)]

def rand_keep(B, gen, lo=4, hi=8):
    rank = torch.rand(B, 16, generator=gen).argsort(1).argsort(1)
    k = torch.randint(lo, hi + 1, (B, 1), generator=gen)
    keep = (rank >= k).float()
    return keep.view(B, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3).reshape(B, 64)

def pack(img, mask=None):
    if mask is None: mask = torch.ones_like(img)
    return torch.cat([img * mask, mask], 1)

def set_lr(opt, frac, base=1e-3):
    lr = base * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(1.0, frac))))
    for g in opt.param_groups: g["lr"] = lr

def deform(x, gen):
    # random small affine warp per sample: rotation +-15deg, scale 0.88-1.12, shear +-0.2, shift +-1px
    B = x.shape[0]
    u = lambda lo, hi: lo + (hi - lo) * torch.rand(B, generator=gen)
    a = u(-0.26, 0.26); s = u(0.88, 1.12); sh = u(-0.2, 0.2); tx = u(-0.25, 0.25); ty = u(-0.25, 0.25)
    c, si = torch.cos(a) / s, torch.sin(a) / s
    theta = torch.stack([torch.stack([c, -si + sh, tx], 1), torch.stack([si, c, ty], 1)], 1)
    grid = F.affine_grid(theta, (B, 1, 8, 8), align_corners=False)
    return F.grid_sample(x.view(B, 1, 8, 8), grid, mode="bilinear", padding_mode="zeros", align_corners=False).reshape(B, 64)

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
    def forward(self, v): return self.net(v)

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    t0 = time.time()
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); pred = nn.Sequential(nn.Linear(EMB_DIM, 64), nn.GELU(), nn.Linear(64, EMB_DIM))
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X.astype(np.float32)); lam = 0.05; T = time_budget_s * 0.85
    while True:
        frac = (time.time() - t0) / T
        if frac >= 1: break
        set_lr(opt, frac)
        b = Xt[torch.randint(0, len(Xt), (256,), generator=gen)]
        zc = enc(pack(b))                                                   # clean target
        za = enc(pack(deform(b, gen), rand_keep(256, gen, 2, 6)))           # deformed + masked contexts
        zb = enc(pack(deform(b, gen), rand_keep(256, gen, 2, 6)))
        loss_pred = F.mse_loss(pred(za), zc) + F.mse_loss(pred(zb), zc)
        loss = (1 - lam) * loss_pred + lam * (sigreg(za) + sigreg(zb) + 2 * sigreg(zc)) / 4
        opt.zero_grad(); loss.backward(); opt.step()
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            return enc(pack(torch.from_numpy(Xnp.astype(np.float32)))).numpy()
    return encode
