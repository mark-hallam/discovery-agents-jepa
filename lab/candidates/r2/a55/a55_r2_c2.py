# IDEA: Digit-shaped invariance prior: the context view gets a random small affine warp (rotation +-15 deg, scale 0.9-1.1, shear, +-1 px translation, via grid_sample) plus a 2-6 patch mask, and predicts the latent of the CLEAN image. Handwriting varies by slant, size and stroke, so predicting the clean latent from warped views teaches invariances that a linear PCA cannot have.
# TAGS: views, masking, data-use
import time, math, numpy as np, torch, torch.nn as nn, torch.nn.functional as F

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

def shift_imgs(x, dx, dy):
    # x: (B,64); dx, dy: (B,) long in {0,1,2} (1 = no shift). Per-sample shift by up to 1 pixel, zero fill.
    B = x.shape[0]
    imgp = F.pad(x.view(B, 8, 8), (1, 1, 1, 1))
    ar = torch.arange(8)
    rows = (dy[:, None] + ar)[:, :, None]; cols = (dx[:, None] + ar)[:, None, :]
    return imgp[torch.arange(B)[:, None, None], rows, cols].reshape(B, 64)

def patch_mask(B, drop, gen):
    rank = torch.rand(B, 16, generator=gen).argsort(1).argsort(1)
    keep = (rank >= drop).float()
    return keep.view(B, 4, 4).repeat_interleave(2, 1).repeat_interleave(2, 2).reshape(B, 64)

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
    def forward(self, v): return self.net(v)

def clean_view(x):
    return torch.cat([x, torch.ones_like(x)], 1)

def affine_view(x, drop, gen):
    B = x.shape[0]
    ang = (torch.rand(B, generator=gen) * 2 - 1) * (15 * math.pi / 180)
    sc = 0.9 + 0.2 * torch.rand(B, generator=gen)
    sh = (torch.rand(B, generator=gen) * 2 - 1) * 0.15
    tr = (torch.rand(2, B, generator=gen) * 2 - 1) * 0.25      # 0.25 normalised units = 1 pixel on 8x8
    c, s = torch.cos(ang) / sc, torch.sin(ang) / sc
    theta = torch.zeros(B, 2, 3)
    theta[:, 0, 0] = c; theta[:, 0, 1] = -s + sh; theta[:, 0, 2] = tr[0]
    theta[:, 1, 0] = s; theta[:, 1, 1] = c;       theta[:, 1, 2] = tr[1]
    grid = F.affine_grid(theta, (B, 1, 8, 8), align_corners=False)
    img = F.grid_sample(x.view(B, 1, 8, 8), grid, mode='bilinear', padding_mode='zeros', align_corners=False).reshape(B, 64)
    m = patch_mask(B, drop, gen)
    return torch.cat([img * m, m], 1)

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    t0 = time.time()
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); pred = nn.Sequential(nn.Linear(EMB_DIM, 64), nn.GELU(), nn.Linear(64, EMB_DIM))
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(np.asarray(X, dtype=np.float32)); lam = 0.05; steps = 0
    B = 256; T = time_budget_s * 0.82
    while True:
        el = time.time() - t0
        if el > T: break
        for g in opt.param_groups: g['lr'] = 1e-3 * min(1.0, (steps + 1) / 50) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * el / T)))
        b = Xt[torch.randint(0, len(Xt), (B,), generator=gen)]
        drop = int(torch.randint(2, 7, (1,), generator=gen))
        zc = enc(affine_view(b, drop, gen))                  # warped + masked context
        zt = enc(clean_view(b))                              # clean target (test-time input)
        loss_pred = F.mse_loss(pred(zc), zt)
        loss = (1 - lam) * loss_pred + lam * (sigreg(zc) + sigreg(zt)) / 2
        opt.zero_grad(); loss.backward(); opt.step(); steps += 1
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(np.asarray(Xnp, dtype=np.float32))
            return enc(clean_view(x)).numpy()
    return encode
