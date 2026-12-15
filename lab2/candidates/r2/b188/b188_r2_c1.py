# IDEA: Richer class-preserving views: context views get a random small affine warp (rotation, anisotropic scale, shear, sub-pixel translation) plus stroke-intensity jitter before heavy patch masking, and predict the embedding of the clean image. 1-pixel shifts alone teach almost no invariance that PCA lacks; handwriting-style nuisances are what a few-shot probe needs removed.
# TAGS: views, masking, optimisation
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

def shift(x, gen, dy=None, dx=None):
    # per-sample integer shift by up to 1 pixel (vectorised); returns (B, 64)
    B = x.shape[0]
    img = F.pad(x.view(B, 8, 8), (1, 1, 1, 1))
    if dy is None:
        dy = torch.randint(0, 3, (B,), generator=gen); dx = torch.randint(0, 3, (B,), generator=gen)
    ar = torch.arange(8)
    rows = (dy[:, None] + ar)[:, :, None].expand(B, 8, 8)
    cols = (dx[:, None] + ar)[:, None, :].expand(B, 8, 8)
    return img[torch.arange(B)[:, None, None], rows, cols].reshape(B, 64)

def patch_keep(B, n_drop, gen):
    # drop n_drop[b] of 16 2x2 patches per sample; returns (B, 16) keep flags
    rank = torch.rand(B, 16, generator=gen).argsort(1).argsort(1)
    return (rank >= n_drop[:, None]).float()

def up(keep16):
    B = keep16.shape[0]
    return keep16.view(B, 4, 4).repeat_interleave(2, 1).repeat_interleave(2, 2).reshape(B, 64)

class Encoder(nn.Module):
    def __init__(self, h=256):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, h), nn.GELU(), nn.Linear(h, h), nn.GELU(), nn.Linear(h, EMB_DIM))
    def forward(self, v): return self.net(v)

def clean(img): return torch.cat([img, torch.ones_like(img)], 1)

def set_lr(opt, base, frac, warm=0.03):
    lr = base * (frac / warm if frac < warm else 0.5 * (1 + math.cos(math.pi * min(1.0, (frac - warm) / (1 - warm)))) * 0.98 + 0.02)
    for g in opt.param_groups: g['lr'] = lr

def affine(x, gen):
    # x: (B,64) -> randomly warped (B,64), bilinear, zero padding
    B = x.shape[0]
    u = lambda lo, hi: torch.rand(B, generator=gen) * (hi - lo) + lo
    r = u(-0.26, 0.26); sx = u(0.85, 1.15); sy = u(0.85, 1.15); sh = u(-0.2, 0.2)
    tx = u(-0.3, 0.3); ty = u(-0.3, 0.3)                      # 0.25 == one pixel
    c, s = torch.cos(r), torch.sin(r)
    th = torch.stack([torch.stack([c * sx, (-s + sh) * sy, tx], 1), torch.stack([s * sx, c * sy, ty], 1)], 1)
    grid = F.affine_grid(th, (B, 1, 8, 8), align_corners=False)
    out = F.grid_sample(x.view(B, 1, 8, 8), grid, mode='bilinear', padding_mode='zeros', align_corners=False).reshape(B, 64)
    gamma = u(0.7, 1.4)[:, None]                                # stroke thickness / contrast jitter
    return out.clamp(0, 1) ** gamma

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); pred = nn.Sequential(nn.Linear(EMB_DIM, 64), nn.GELU(), nn.Linear(64, EMB_DIM))
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X); lam = 0.05; t0 = time.time(); B = 256; lim = time_budget_s * 0.85
    while True:
        el = time.time() - t0
        if el >= lim: break
        set_lr(opt, 2e-3, el / lim)
        b = Xt[torch.randint(0, len(Xt), (B,), generator=gen)]
        bb = torch.cat([b, b])
        img = affine(bb, gen)
        # a quarter of the context views use plain integer shifts so unblurred strokes are also seen under masks
        plain = (torch.rand(2 * B, 1, generator=gen) < 0.25).float()
        img = plain * shift(bb, gen) + (1 - plain) * img
        m = up(patch_keep(2 * B, torch.randint(3, 10, (2 * B,), generator=gen), gen))
        ctx = torch.cat([img * m, m], 1)
        # clean targets: half exactly as seen at probe time, half with a 1-pixel shift
        tgt_img = torch.cat([b[:B // 2], shift(b[B // 2:], gen)])
        z = enc(torch.cat([ctx, clean(tgt_img)])); zc, zt = z[:2 * B], z[2 * B:]
        loss_pred = F.mse_loss(pred(zc), torch.cat([zt, zt]))
        loss = (1 - lam) * loss_pred + lam * (sigreg(zt) + 0.5 * sigreg(zc[:B]) + 0.5 * sigreg(zc[B:])) / 2
        opt.zero_grad(); loss.backward(); opt.step()
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            return enc(clean(torch.from_numpy(Xnp.astype(np.float32)))).numpy()
    return encode
