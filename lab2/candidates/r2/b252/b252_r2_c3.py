# IDEA: Question the view family itself: shift+mask are not the nuisances that separate one writer's digit from another's. Borrowing handwriting-OCR deformation models (Simard-style), views are random small affine warps (rotation, scale, shear, sub-pixel shift) plus stroke-gain jitter, then masked; four such views predict the EMA-teacher embedding of the clean image, with SIGReg on the online clean embeddings. Predicting across writer-style deformations should make the latent encode digit identity.
# TAGS: views, masking, target-encoder, objective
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

def patch_mask(img, gen, max_drop):
    # img (B,8,8): drop 0..max_drop of the 16 2x2 patches per sample; return (B,128) = [masked pixels, mask]
    B = img.shape[0]
    rank = torch.rand(B, 16, generator=gen).argsort(1).argsort(1)
    n_drop = torch.randint(0, max_drop + 1, (B, 1), generator=gen)
    keep = (rank >= n_drop).float()
    mask = keep.view(B, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3).view(B, 8, 8)
    return torch.cat([(img * mask).reshape(B, 64), mask.reshape(B, 64)], 1)

def make_view(x, gen, max_drop=6):
    # per-sample shift by up to 1 pixel, then patch masking (vectorised)
    B = x.shape[0]
    pad = F.pad(x.view(B, 8, 8), (1, 1, 1, 1))
    dy = torch.randint(0, 3, (B,), generator=gen); dx = torch.randint(0, 3, (B,), generator=gen)
    ar = torch.arange(8)
    ys = (dy[:, None] + ar)[:, :, None]; xs = (dx[:, None] + ar)[:, None, :]
    img = pad[torch.arange(B)[:, None, None], ys, xs]
    return patch_mask(img, gen, max_drop)

def clean_view(x):
    return torch.cat([x, torch.ones_like(x)], 1)

def set_lr(opt, frac, base=2e-3, warm=0.03):
    lr = base * frac / warm if frac < warm else base * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(1.0, (frac - warm) / (1 - warm)))))
    for g in opt.param_groups: g['lr'] = lr

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
    def forward(self, v): return self.net(v)

def warp_view(x, gen, max_drop=5):
    B = x.shape[0]
    r = lambda lo, hi: lo + (hi - lo) * torch.rand(B, generator=gen)
    ang = r(-0.26, 0.26); sx = r(0.82, 1.18); sy = r(0.82, 1.18); sh = r(-0.25, 0.25)
    cos, sin = torch.cos(ang), torch.sin(ang)
    theta = torch.zeros(B, 2, 3)
    theta[:, 0, 0] = cos / sx; theta[:, 0, 1] = (-sin + sh * cos) / sx
    theta[:, 1, 0] = sin / sy; theta[:, 1, 1] = (cos + sh * sin) / sy
    theta[:, 0, 2] = r(-0.25, 0.25); theta[:, 1, 2] = r(-0.25, 0.25)      # up to 1 pixel, sub-pixel
    grid = F.affine_grid(theta, (B, 1, 8, 8), align_corners=False)
    img = F.grid_sample(x.view(B, 1, 8, 8), grid, mode='bilinear', padding_mode='zeros', align_corners=False).view(B, 8, 8)
    img = (img * r(0.8, 1.2)[:, None, None]).clamp(0, 1) ** r(0.7, 1.4)[:, None, None]   # stroke gain / thickness jitter
    return patch_mask(img, gen, max_drop)

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); pred = nn.Sequential(nn.Linear(EMB_DIM, 64), nn.GELU(), nn.Linear(64, EMB_DIM))
    tgt = copy.deepcopy(enc)
    for p in tgt.parameters(): p.requires_grad_(False)
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=2e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X.astype(np.float32)); N = len(Xt)
    lam = 0.05; t0 = time.time(); T = time_budget_s * 0.85; step = 0; V = 4; B = 192
    while True:
        frac = (time.time() - t0) / T
        if frac >= 1: break
        set_lr(opt, frac)
        b = Xt[torch.randint(0, N, (B,), generator=gen)]
        cv = clean_view(b)
        with torch.no_grad(): target = tgt(cv)
        zc = enc(cv)
        zv = enc(warp_view(b.repeat(V, 1), gen))
        loss_pred = F.mse_loss(pred(zv), target.repeat(V, 1)) + 0.5 * F.mse_loss(pred(zc), target)
        loss = (1 - lam) * loss_pred + lam * (sigreg(zc) + 0.5 * sigreg(zv[:B]))
        opt.zero_grad(); loss.backward(); opt.step(); step += 1
        with torch.no_grad():
            for pt, po in zip(tgt.parameters(), enc.parameters()): pt.mul_(0.98).add_(po, alpha=0.02)
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            return enc(clean_view(torch.from_numpy(Xnp.astype(np.float32)))).numpy()
    return encode
