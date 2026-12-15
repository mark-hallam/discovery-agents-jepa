# IDEA: Question the assumption that patch masking plus a 1-pixel shift is the right corruption for digits. Borrow from mathematical morphology and image registration: context views are random small affine warps (rotation, scale, shear, translation) plus stroke dilation/erosion and light masking, all class-preserving nuisances that PCA cannot be invariant to; they predict the EMA teacher's latent of the CLEAN image. encode() averages the latent over the centre and four 1-pixel shifts (shift pooling).
# TAGS: views, masking, target-encoder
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

def make_view(x, gen, max_drop=3):
    # Per-sample random affine warp + morphological stroke change + light 2x2 patch masking.
    B = x.shape[0]
    img = x.view(B, 1, 8, 8)
    r = lambda lo, hi: lo + (hi - lo) * torch.rand(B, generator=gen)
    ang = r(-0.26, 0.26); sc = r(0.88, 1.12); sh = r(-0.18, 0.18)
    tx = r(-0.3, 0.3); ty = r(-0.3, 0.3)          # 0.25 = one pixel in normalised coords
    c, s = torch.cos(ang), torch.sin(ang)
    theta = torch.stack([torch.stack([c / sc, (-s + sh) / sc, tx], 1),
                         torch.stack([s / sc, c / sc, ty], 1)], 1)
    grid = F.affine_grid(theta, (B, 1, 8, 8), align_corners=False)
    img = F.grid_sample(img, grid, mode='bilinear', padding_mode='zeros', align_corners=False)
    morph = torch.randint(0, 3, (B,), generator=gen)
    dil = F.max_pool2d(img, 3, 1, 1); ero = -F.max_pool2d(-img, 3, 1, 1)
    a = r(0.3, 0.7).view(B, 1, 1, 1)
    img = torch.where((morph == 1).view(B, 1, 1, 1), (1 - a) * img + a * dil, img)
    img = torch.where((morph == 2).view(B, 1, 1, 1), (1 - a) * img + a * ero, img)
    img = img.clamp(0, 1).view(B, 8, 8)
    rank = torch.rand(B, 16, generator=gen).argsort(1).argsort(1)
    n_drop = torch.randint(0, max_drop + 1, (B, 1), generator=gen)
    keep = (rank >= n_drop).float()
    mask = keep.view(B, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3).view(B, 8, 8)
    img = img * mask
    return torch.cat([img.reshape(B, 64), mask.reshape(B, 64)], 1)

def clean_view(x):
    return torch.cat([x, torch.ones_like(x)], 1)

def shift(x, dx, dy):
    img = F.pad(x.view(-1, 8, 8), (1, 1, 1, 1))
    return img[:, 1 + dy:9 + dy, 1 + dx:9 + dx].reshape(-1, 64)

def set_lr(opt, frac, base=2e-3, warm=0.03):
    lr = base * frac / warm if frac < warm else base * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(1.0, (frac - warm) / (1 - warm)))))
    for g in opt.param_groups: g['lr'] = lr

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
    def forward(self, v): return self.net(v)

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); pred = nn.Sequential(nn.Linear(EMB_DIM, 64), nn.GELU(), nn.Linear(64, EMB_DIM))
    tgt = copy.deepcopy(enc)
    for p in tgt.parameters(): p.requires_grad_(False)
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=2e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X.astype(np.float32)); N = len(Xt)
    lam = 0.05; t0 = time.time(); T = time_budget_s * 0.85; step = 0
    while True:
        frac = (time.time() - t0) / T
        if frac >= 1: break
        set_lr(opt, frac)
        b = Xt[torch.randint(0, N, (256,), generator=gen)]
        with torch.no_grad(): target = tgt(clean_view(b))
        za, zb = enc(make_view(b, gen)), enc(make_view(b, gen))
        zc = enc(clean_view(b))
        loss_pred = F.mse_loss(pred(za), target) + F.mse_loss(pred(zb), target) \
            + 0.5 * (F.mse_loss(pred(za), zb.detach()) + F.mse_loss(pred(zb), za.detach()))
        loss = (1 - lam) * loss_pred + lam * (sigreg(za) + sigreg(zb) + sigreg(zc)) / 3
        opt.zero_grad(); loss.backward(); opt.step(); step += 1
        with torch.no_grad():
            m = 0.98
            for pt, po in zip(tgt.parameters(), enc.parameters()): pt.mul_(m).add_(po, alpha=1 - m)
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32))
            z = 2 * enc(clean_view(x))
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)): z = z + enc(clean_view(shift(x, dx, dy)))
            return (z / 6).numpy()
    return encode
