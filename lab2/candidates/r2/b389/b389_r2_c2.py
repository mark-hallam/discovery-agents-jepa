# IDEA: Under whitening (moment reg) and the probe's StandardScaler every embedding dim gets equal weight, so any factor both views share but classes do not (slant, size, stroke thickness, ink contrast) steals a full dim from class identity: JEPA encodes whatever is shared. Give each complementary half its own independent sub-pixel affine warp, thickness and contrast so style is no longer predictable across views, while both still predict the clean-image latent.
# TAGS: views, masking, data-use, regularizer
import time, math, numpy as np, torch, torch.nn as nn, torch.nn.functional as F

EMB_DIM = 16

def shift(x, gen):
    # per-sample random shift by up to 1 pixel (vectorised)
    B = x.shape[0]
    img = F.pad(x.view(B, 1, 8, 8), (1, 1, 1, 1))
    win = img.unfold(2, 8, 1).unfold(3, 8, 1)            # (B,1,3,3,8,8)
    dy = torch.randint(0, 3, (B,), generator=gen); dx = torch.randint(0, 3, (B,), generator=gen)
    return win[torch.arange(B), 0, dy, dx].reshape(B, 64)

def patch_keep(B, n_drop, gen):
    r = torch.rand(B, 16, generator=gen).argsort(1).argsort(1)
    return (r >= n_drop).float()

def up(keep):
    B = keep.shape[0]
    return keep.view(B, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3).reshape(B, 64)

def view(img, mask):
    return torch.cat([img * mask, mask], 1)

def set_lr(opt, frac, base=1e-3):
    lr = base * min(1.0, frac / 0.03 + 0.05) * (0.5 * (1 + math.cos(math.pi * min(frac, 1.0)))) + 1e-5
    for g in opt.param_groups: g["lr"] = lr

def moment_reg(z):
    # second moments only: unit per-dim std + decorrelation. Higher moments (cluster shape) left free.
    z = z - z.mean(0)
    std = (z.var(0) + 1e-4).sqrt()
    cov = (z.T @ z) / (z.shape[0] - 1)
    off = cov - torch.diag(torch.diag(cov))
    return F.relu(1 - std).pow(2).mean() + (std - 1).pow(2).mean() * 0.1 + off.pow(2).sum() / z.shape[1]

def style(x, gen):
    # Independent nuisance per view, ranges ~ within-class pose/ink spread of handwritten digits:
    # rotation +-12 deg, shear +-0.2, scale 0.9-1.1, translation +-1 px (continuous), thickness, gamma.
    B = x.shape[0]
    u = lambda lo, hi: lo + (hi - lo) * torch.rand(B, generator=gen)
    th = u(-12, 12) * math.pi / 180; sh = u(-0.2, 0.2); sc = u(0.9, 1.1)
    tx = u(-0.25, 0.25); ty = u(-0.25, 0.25)              # 1 px = 0.25 in normalised coords (8 px span 2)
    c, s = torch.cos(th), torch.sin(th)
    a11 = c / sc; a12 = (-s + sh * c) / sc; a21 = s / sc; a22 = (c + sh * s) / sc
    theta = torch.stack([torch.stack([a11, a12, tx], 1), torch.stack([a21, a22, ty], 1)], 1)
    img = x.view(B, 1, 8, 8)
    grid = F.affine_grid(theta, (B, 1, 8, 8), align_corners=False)
    img = F.grid_sample(img, grid, mode='bilinear', padding_mode='zeros', align_corners=False)
    thick = u(-0.3, 0.4).view(B, 1, 1, 1)                  # >0 dilate, <0 erode, as a partial blend
    dil = F.max_pool2d(img, 3, 1, 1); ero = -F.max_pool2d(-img, 3, 1, 1)
    img = torch.where(thick > 0, img + thick * (dil - img), img + (-thick) * (ero - img))
    gamma = torch.exp(u(-0.4, 0.4)).view(B, 1, 1, 1)
    img = img.clamp(0, 1).clamp_min(1e-6).pow(gamma) * (img > 1e-6).float()
    return img.reshape(B, 64)

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
    def forward(self, v): return self.net(v)

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); pred = nn.Sequential(nn.Linear(EMB_DIM, 64), nn.GELU(), nn.Linear(64, EMB_DIM))
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X); t0 = time.time(); T = time_budget_s * 0.85; B = 256
    ones = torch.ones(B, 64)
    while True:
        frac = (time.time() - t0) / T
        if frac >= 1: break
        set_lr(opt, frac)
        b = Xt[torch.randint(0, len(Xt), (B,), generator=gen)]
        keep = patch_keep(B, 8, gen)                         # complementary patch halves
        za = enc(view(style(b, gen), up(keep)))              # each half has its OWN style draw
        zb = enc(view(style(b, gen), up(1 - keep)))
        zf = enc(view(b, ones))                              # clean, unstyled image = encode-time input
        loss_pred = F.mse_loss(pred(za), zb) + F.mse_loss(pred(zb), za) + 0.5 * (F.mse_loss(pred(za), zf) + F.mse_loss(pred(zb), zf))
        reg = (moment_reg(za) + moment_reg(zb) + moment_reg(zf)) / 3
        loss = loss_pred + 2.0 * reg
        opt.zero_grad(); loss.backward(); opt.step()
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32))
            return enc(torch.cat([x, torch.ones_like(x)], 1)).numpy()
    return encode
