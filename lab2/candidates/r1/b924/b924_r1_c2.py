# IDEA: Borrow tangent-distance invariances from classical handwriting recognition (Simard): views are random small affine warps (rotation, scale, shear, sub-pixel translation) plus stroke-intensity jitter, far richer than a 1-pixel shift, so latent prediction must discard writing style and keep digit identity. The returned encoder is a Polyak (EMA) average of the weights, from stochastic approximation, to remove late-training noise.
# TAGS: views, optimisation, other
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
    # per-batch random shift by up to 1 pixel (as in the baseline)
    B = x.shape[0]
    img = F.pad(x.view(B, 1, 8, 8), (1, 1, 1, 1))
    dx, dy = torch.randint(0, 3, (2,), generator=gen).tolist()
    return img[:, :, dy:dy + 8, dx:dx + 8]

def up(keep):
    # (B,16) patch keep-mask -> (B,1,8,8) pixel mask
    return keep.view(-1, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3)

def pack(img, mask):
    B = img.shape[0]
    return torch.cat([(img * mask).reshape(B, 64), mask.expand(B, 1, 8, 8).reshape(B, 64)], 1)

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
    def forward(self, v): return self.net(v)

def make_encode(enc):
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32))
            return enc(torch.cat([x, torch.ones_like(x)], 1)).numpy()
    return encode

def set_lr(opt, frac, base=1e-3):
    # time-based cosine schedule with short warmup
    lr = base * min(1.0, frac / 0.03 + 0.05) * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(frac, 1.0))))
    for g in opt.param_groups: g['lr'] = lr

def warp(x, gen):
    # per-sample random affine warp of 8x8 images, bilinear, zero padding
    B = x.shape[0]
    u = lambda lo, hi: lo + (hi - lo) * torch.rand(B, generator=gen)
    ang = u(-0.26, 0.26); sx = u(0.85, 1.15); sy = u(0.85, 1.15); sh = u(-0.2, 0.2)
    tx = u(-0.3, 0.3); ty = u(-0.3, 0.3)            # 0.25 = one pixel
    c, s = torch.cos(ang), torch.sin(ang)
    theta = torch.stack([torch.stack([sx * c, -s + sh, tx], 1), torch.stack([s, sy * c, ty], 1)], 1)
    grid = F.affine_grid(theta, (B, 1, 8, 8), align_corners=False)
    img = F.grid_sample(x.view(B, 1, 8, 8), grid, mode='bilinear', padding_mode='zeros', align_corners=False)
    gain = u(0.8, 1.2).view(B, 1, 1, 1); gamma = u(0.7, 1.4).view(B, 1, 1, 1)
    return (img.clamp(0, 1) + 1e-6).pow(gamma) * gain

def make_view(b, gen):
    B = b.shape[0]
    r = torch.rand(B, 16, generator=gen).argsort(1).argsort(1)
    return pack(warp(b, gen), up((r >= 4).float()))

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); pred = nn.Sequential(nn.Linear(EMB_DIM, 64), nn.GELU(), nn.Linear(64, EMB_DIM))
    avg = Encoder(); avg.load_state_dict(enc.state_dict())
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X); lam = 0.05; t0 = time.time(); B = 256; limit = time_budget_s * 0.82
    while True:
        el = time.time() - t0
        if el >= limit: break
        frac = el / limit; set_lr(opt, frac)
        b = Xt[torch.randint(0, len(Xt), (B,), generator=gen)]
        za, zb = enc(make_view(b, gen)), enc(make_view(b, gen))
        loss_pred = F.mse_loss(pred(za), zb) + F.mse_loss(pred(zb), za)
        loss = (1 - lam) * loss_pred + lam * (sigreg(za) + sigreg(zb)) / 2
        opt.zero_grad(); loss.backward(); opt.step()
        d = 0.0 if frac < 0.5 else 0.995          # start averaging in the second half only
        with torch.no_grad():
            for pa, pe in zip(avg.parameters(), enc.parameters()): pa.mul_(d).add_(pe, alpha=1 - d)
    return make_encode(avg)
