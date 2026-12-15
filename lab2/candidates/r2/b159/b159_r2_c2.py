# IDEA: Handwriting-deformation views: context views get a random small affine warp (rotation, scale, shear, sub-pixel translation) plus stroke-intensity jitter before heavy patch masking, and predict the embedding of a clean, only mildly warped target. Shift+mask alone never teaches invariance to writing style; affine warps are the class-preserving variation between writers, which is what a 10-labels-per-class probe needs the embedding to ignore.
# TAGS: views, data-use, masking
import time, math, copy, numpy as np, torch, torch.nn as nn, torch.nn.functional as F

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

_AR = torch.arange(8)

def shift(x, gen):
    # per-sample random shift by up to 1 pixel (vectorised); returns (B, 64)
    B = x.shape[0]
    img = F.pad(x.view(B, 8, 8), (1, 1, 1, 1))
    dy = torch.randint(0, 3, (B,), generator=gen); dx = torch.randint(0, 3, (B,), generator=gen)
    rows = (dy[:, None] + _AR)[:, :, None].expand(B, 8, 8)
    cols = (dx[:, None] + _AR)[:, None, :].expand(B, 8, 8)
    return img[torch.arange(B)[:, None, None], rows, cols].reshape(B, 64)

def patch_mask(B, lo, hi, gen):
    # drop a random number in [lo, hi] of the 16 2x2 patches per sample; (B, 64) keep mask
    rank = torch.rand(B, 16, generator=gen).argsort(1).argsort(1)
    k = torch.randint(lo, hi + 1, (B, 1), generator=gen)
    keep = (rank >= k).float()
    return keep.view(B, 4, 4).repeat_interleave(2, 1).repeat_interleave(2, 2).reshape(B, 64)

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
    def forward(self, v): return self.net(v)

def set_lr(opt, frac, base=2e-3, warm=0.03):
    lr = base * (frac / warm if frac < warm else 0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(1.0, (frac - warm) / (1 - warm)))))
    for g in opt.param_groups: g['lr'] = lr

def affine(x, gen, s=1.0):
    # random affine warp of (B,64) images, strength s. 1 pixel = 0.25 in normalised coords.
    B = x.shape[0]
    u = lambda a: (torch.rand(B, generator=gen) * 2 - 1) * a * s
    rot = u(0.26); sh = u(0.25); sx = 1 + u(0.15); sy = 1 + u(0.15)
    tx = u(0.28); ty = u(0.28)
    c, sn = torch.cos(rot), torch.sin(rot)
    theta = torch.stack([torch.stack([sx * c, -sy * sn + sh * sx * c, tx], 1),
                         torch.stack([sx * sn, sy * c + sh * sx * sn, ty], 1)], 1)       # (B,2,3)
    grid = F.affine_grid(theta, (B, 1, 8, 8), align_corners=False)
    out = F.grid_sample(x.view(B, 1, 8, 8), grid, mode='bilinear', padding_mode='zeros', align_corners=False)
    return out.reshape(B, 64)

def jitter(img, gen):
    # stroke-intensity jitter: random gain and gamma per sample (images stay in [0, ~1.2])
    B = img.shape[0]
    gain = 0.8 + 0.4 * torch.rand(B, 1, generator=gen)
    gamma = torch.exp((torch.rand(B, 1, generator=gen) - 0.5) * 0.6)
    return gain * img.clamp(min=0).pow(gamma)

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); pred = nn.Sequential(nn.Linear(EMB_DIM, 64), nn.GELU(), nn.Linear(64, EMB_DIM))
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X); lam = 0.05; B = 256
    t0 = time.time(); T = time_budget_s * 0.8; el = 0.0; slow = 0.0
    while True:
        now = time.time() - t0; slow = max(slow, now - el); el = now
        if el + 2 * slow >= T: break
        set_lr(opt, el / T)
        b = Xt[torch.randint(0, len(Xt), (B,), generator=gen)]
        bb = torch.cat([b, b])
        m = patch_mask(2 * B, 3, 9, gen)
        ctx = torch.cat([jitter(affine(bb, gen, 1.0), gen) * m, m], 1)   # warped, jittered, masked contexts
        # target: half exactly clean (the test-time input distribution), half mildly warped
        tw = affine(b, gen, 0.35)
        use_w = (torch.rand(B, 1, generator=gen) < 0.5).float()
        ts = use_w * tw + (1 - use_w) * b
        tgt = torch.cat([ts, torch.ones_like(ts)], 1)
        z = enc(torch.cat([ctx, tgt])); zc, zt = z[:2 * B], z[2 * B:]
        loss_pred = F.mse_loss(pred(zc), torch.cat([zt, zt]))
        reg = 0.5 * sigreg(zt) + 0.25 * (sigreg(zc[:B]) + sigreg(zc[B:]))
        loss = (1 - lam) * loss_pred + lam * reg
        opt.zero_grad(); loss.backward(); opt.step()
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32))
            return enc(torch.cat([x, torch.ones_like(x)], 1)).numpy()
    return encode
