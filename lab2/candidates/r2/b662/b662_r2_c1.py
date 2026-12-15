# IDEA: Question the assumption that the only nuisance is a 1-pixel shift: handwriting varies by small rotation, scale, shear and slant, and with 1,300 images the encoder only learns invariances the views expose. Views are random smooth affine warps (rotation +-15 deg, scale 0.88-1.12, shear, sub-pixel translation, bilinear resampling) plus 0-6 dropped patches; each predicts the EMA-teacher latent of the clean image, with a second-moment (variance/decorrelation) regularizer instead of SIGReg so class clusters may be non-Gaussian.
# TAGS: views, target-encoder, regularizer, masking
import time, math, numpy as np, torch, torch.nn as nn, torch.nn.functional as F

EMB_DIM = 16

def shift(x, gen):
    # per-sample random shift by up to 1 pixel (vectorised)
    B = x.shape[0]
    img = F.pad(x.view(B, 1, 8, 8), (1, 1, 1, 1))
    win = img.unfold(2, 8, 1).unfold(3, 8, 1)            # (B,1,3,3,8,8)
    dy = torch.randint(0, 3, (B,), generator=gen); dx = torch.randint(0, 3, (B,), generator=gen)
    return win[torch.arange(B), 0, dy, dx].reshape(B, 64)

def patch_keep(B, kmin, kmax, gen):
    # (B,16) 0/1 keep map over 2x2 patches, dropping kmin..kmax patches per sample
    r = torch.rand(B, 16, generator=gen).argsort(1).argsort(1)
    k = torch.randint(kmin, kmax + 1, (B, 1), generator=gen)
    return (r >= k).float()

def up(keep):
    B = keep.shape[0]
    return keep.view(B, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3).reshape(B, 64)

def view(img, mask):
    return torch.cat([img * mask, mask], 1)

def clean_view(x):
    return torch.cat([x, torch.ones_like(x)], 1)

def moment_reg(z):
    # second moments only: unit std per dim + decorrelated dims; higher moments (cluster shape) left free
    z = z - z.mean(0)
    std = (z.var(0) + 1e-4).sqrt()
    cov = (z.T @ z) / (z.shape[0] - 1)
    off = cov - torch.diag(torch.diag(cov))
    return F.relu(1 - std).pow(2).mean() + 0.1 * (std - 1).pow(2).mean() + off.pow(2).sum() / z.shape[1]

def set_lr(opt, frac, base=1e-3):
    lr = base * min(1.0, frac / 0.05 + 0.02) * (0.5 * (1 + math.cos(math.pi * min(frac, 1.0))) * 0.98 + 0.02)
    for g in opt.param_groups: g["lr"] = lr

def ema(tea, enc, m):
    with torch.no_grad():
        for pt, ps in zip(tea.parameters(), enc.parameters()): pt.mul_(m).add_(ps, alpha=1 - m)

class Encoder(nn.Module):
    def __init__(self, out=EMB_DIM):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, out))
    def forward(self, v): return self.net(v)

def make_encode(enc):
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32))
            return enc(clean_view(x)).numpy()
    return encode

def affine_view_img(x, gen, strength=1.0):
    # random small affine warp of each 8x8 image (a diffeomorphism-like nuisance), bilinear, zero outside
    B = x.shape[0]
    u = lambda lo, hi: lo + (hi - lo) * torch.rand(B, generator=gen)
    th = u(-0.26, 0.26) * strength                      # ~ +-15 degrees
    sc = torch.exp(u(-0.12, 0.12) * strength)
    sh = u(-0.18, 0.18) * strength
    tx = u(-0.3, 0.3) * strength; ty = u(-0.3, 0.3) * strength   # ~ +-1.2 px in normalised coords
    c, s = torch.cos(th), torch.sin(th)
    A = torch.zeros(B, 2, 3)
    A[:, 0, 0] = c / sc; A[:, 0, 1] = (-s + sh * c) / sc; A[:, 0, 2] = tx
    A[:, 1, 0] = s / sc; A[:, 1, 1] = (c + sh * s) / sc; A[:, 1, 2] = ty
    grid = F.affine_grid(A, (B, 1, 8, 8), align_corners=False)
    out = F.grid_sample(x.view(B, 1, 8, 8), grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    return out.reshape(B, 64).clamp(0, 1)

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); tea = Encoder(); tea.load_state_dict(enc.state_dict())
    for p in tea.parameters(): p.requires_grad_(False)
    pred = nn.Sequential(nn.Linear(EMB_DIM, 64), nn.GELU(), nn.Linear(64, EMB_DIM))
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X); t0 = time.time(); T = time_budget_s * 0.85; B = 256
    while True:
        frac = (time.time() - t0) / T
        if frac >= 1: break
        set_lr(opt, frac, 1.5e-3)
        b = Xt[torch.randint(0, len(Xt), (B,), generator=gen)]
        st = min(1.0, 0.3 + frac / 0.3)                  # ramp warp strength in early training
        va = view(affine_view_img(b, gen, st), up(patch_keep(B, 0, 6, gen)))
        vb = view(affine_view_img(b, gen, st), up(patch_keep(B, 0, 6, gen)))
        za, zb = enc(va), enc(vb)
        zf = enc(clean_view(b))
        with torch.no_grad(): zt = tea(clean_view(b))
        loss_pred = F.mse_loss(pred(za), zt) + F.mse_loss(pred(zb), zt) + 0.5 * F.mse_loss(pred(za), zb.detach())
        reg = (moment_reg(za) + moment_reg(zb) + moment_reg(zf)) / 3
        loss = loss_pred + 2.0 * reg
        opt.zero_grad(); loss.backward(); opt.step()
        ema(tea, enc, 0.99 + 0.009 * frac)
    return make_encode(enc)
