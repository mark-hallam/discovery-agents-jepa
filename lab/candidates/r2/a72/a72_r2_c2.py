# IDEA: Clean-target JEPA whose context view gets class-preserving geometric and photometric warps (per-sample rotation +-15 deg, scale, shear, sub-pixel shift, stroke gain) plus patch masking, so predicting the clean image's latent forces invariance to handwriting style variation that integer shifts and masks never expose, which is exactly the nuisance a 10-shot linear probe cannot average out.
# TAGS: views, data-use, masking
import time, copy, math, numpy as np, torch, torch.nn as nn, torch.nn.functional as F

EMB_DIM = 16

def sigreg(z, n_dirs=64, n_t=17):
    # Epps-Pulley statistic of random 1-D projections against N(0,1)
    D = z.shape[1]
    A = torch.randn(D, n_dirs, device=z.device); A = A / A.norm(dim=0, keepdim=True)
    p = z @ A                                     # (N, n_dirs)
    t = torch.linspace(-5, 5, n_t, device=z.device)
    pt = p.unsqueeze(-1) * t                      # (N, n_dirs, n_t)
    re = torch.cos(pt).mean(0); im = torch.sin(pt).mean(0)
    target = torch.exp(-0.5 * t ** 2)
    err = (re - target) ** 2 + im ** 2
    w = torch.exp(-0.5 * t ** 2)
    return torch.trapezoid(err * w, t, dim=-1).mean() * z.shape[0]

def patch_mask(B, drop, gen):
    # per-sample: drop `drop` of 16 2x2 patches (drop may be a (B,) tensor). Returns (B, 8, 8).
    rank = torch.rand(B, 16, generator=gen).argsort(1).argsort(1)
    if not torch.is_tensor(drop): drop = torch.full((B,), int(drop))
    keep = (rank >= drop[:, None]).float()
    return keep.view(B, 4, 4).repeat_interleave(2, 1).repeat_interleave(2, 2)

def shift_imgs(x, gen):
    # per-sample random integer shift by up to 1 pixel, zero fill. Returns (B, 8, 8).
    B = x.shape[0]
    imgp = F.pad(x.view(B, 8, 8), (1, 1, 1, 1))
    d = torch.randint(0, 3, (2, B), generator=gen)
    ar = torch.arange(8)
    rows = (d[1][:, None] + ar)[:, :, None]; cols = (d[0][:, None] + ar)[:, None, :]
    return imgp[torch.arange(B)[:, None, None], rows, cols]

def clean_view(x):
    return torch.cat([x, torch.ones_like(x)], 1)

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
    def forward(self, v): return self.net(v)

def make_context(b, gen):
    # Class-preserving geometric + photometric augmentation of the context view, then patch masking.
    # Per sample: rotation +-15 deg, isotropic scale 0.88-1.12, shear +-0.15, sub-pixel translation +-1 px,
    # stroke-intensity gain 0.75-1.25; then drop 1-6 of 16 2x2 patches.
    B = b.shape[0]
    u = torch.rand(B, 6, generator=gen)
    ang = (u[:, 0] * 2 - 1) * (15 * math.pi / 180)
    sc = 0.88 + 0.24 * u[:, 1]
    sh = (u[:, 2] * 2 - 1) * 0.15
    tx = (u[:, 3] * 2 - 1) * 0.25; ty = (u[:, 4] * 2 - 1) * 0.25   # 1 px = 0.25 in [-1,1] coords for 8 px
    gain = 0.75 + 0.5 * u[:, 5]
    c, s = torch.cos(ang) / sc, torch.sin(ang) / sc
    theta = torch.stack([torch.stack([c, -s + sh, tx], 1), torch.stack([s, c, ty], 1)], 1)  # (B,2,3)
    grid = F.affine_grid(theta, (B, 1, 8, 8), align_corners=False)
    img = F.grid_sample(b.view(B, 1, 8, 8), grid, mode='bilinear', padding_mode='zeros', align_corners=False)[:, 0]
    img = (img * gain[:, None, None]).clamp(0, 1)
    drop = torch.randint(1, 7, (B,), generator=gen)
    m = patch_mask(B, drop, gen)
    return torch.cat([(img * m).reshape(B, 64), m.reshape(B, 64)], 1)

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    t0 = time.time()
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); pred = nn.Sequential(nn.Linear(EMB_DIM, 64), nn.GELU(), nn.Linear(64, EMB_DIM))
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(np.asarray(X, dtype=np.float32)); lam = 0.05
    budget = time_budget_s * 0.85; steps = 0
    while time.time() - t0 < budget:
        b = Xt[torch.randint(0, len(Xt), (256,), generator=gen)]
        zt = enc(clean_view(b))                      # target: clean image (exact test-time input)
        zc = enc(make_context(b, gen))               # context: warped + masked
        loss_pred = F.mse_loss(pred(zc), zt)
        loss = (1 - lam) * loss_pred + lam * (sigreg(zc) + sigreg(zt)) / 2
        opt.zero_grad(); loss.backward(); opt.step(); steps += 1
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(np.asarray(Xnp, dtype=np.float32))
            return enc(clean_view(x)).numpy()
    return encode
