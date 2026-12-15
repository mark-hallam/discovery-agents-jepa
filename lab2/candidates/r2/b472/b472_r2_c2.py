# IDEA: Assumption dropped: "views are made by pixel masking and integer shifts". A 10-shot probe needs invariance to within-class variation (slant, size, shear, stroke width), so the contexts are randomly affine-warped, thickened and masked digits that must predict the latent of the CLEAN image; prediction then teaches the encoder exactly the nuisances to discard.
# TAGS: views, masking, data-use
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
    # per-sample random shift by up to 1 pixel (vectorised)
    B = x.shape[0]
    img = F.pad(x.view(B, 1, 8, 8), (1, 1, 1, 1))
    patches = F.unfold(img, 8)                                  # (B, 64, 9)
    idx = torch.randint(0, 9, (B,), generator=gen)
    return patches[torch.arange(B), :, idx]                     # (B, 64)

def up(keep):
    B = keep.shape[0]
    return keep.view(B, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3).reshape(B, 64)

def rand_keep(B, n_drop, gen):
    # (B,16) 0/1 keep map with exactly n_drop zeros per row (vectorised)
    rank = torch.rand(B, 16, generator=gen).argsort(1).argsort(1)
    return (rank >= n_drop).float()

def deform(x, gen):
    # per-sample small affine warp (rotation, anisotropic scale, shear, sub-pixel translation) and
    # occasional stroke thickening: the kinds of variation found WITHIN a digit class.
    B = x.shape[0]
    ang = (torch.rand(B, generator=gen) - 0.5) * 0.5            # +-0.25 rad (~14 deg)
    sx = 1 + (torch.rand(B, generator=gen) - 0.5) * 0.3         # 0.85..1.15
    sy = 1 + (torch.rand(B, generator=gen) - 0.5) * 0.3
    sh = (torch.rand(B, generator=gen) - 0.5) * 0.4             # shear +-0.2
    tx = (torch.rand(B, generator=gen) - 0.5) * 0.5             # +-1 pixel in normalised coords
    ty = (torch.rand(B, generator=gen) - 0.5) * 0.5
    c, s = torch.cos(ang), torch.sin(ang)
    theta = torch.stack([torch.stack([sx * c, -sx * s + sh, tx], 1),
                         torch.stack([sy * s, sy * c, ty], 1)], 1)  # (B, 2, 3)
    img = x.view(B, 1, 8, 8)
    grid = F.affine_grid(theta, (B, 1, 8, 8), align_corners=False)
    img = F.grid_sample(img, grid, mode='bilinear', padding_mode='zeros', align_corners=False)
    thick = (torch.rand(B, 1, 1, 1, generator=gen) < 0.25).float()
    img = thick * torch.maximum(img, 0.6 * F.max_pool2d(img, 3, 1, 1)) + (1 - thick) * img
    return img.clamp(0, 1).reshape(B, 64)

def pack(img, mask):
    return torch.cat([img * mask, mask], 1)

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
            v = torch.cat([x, torch.ones_like(x)], 1)
            return enc(v).numpy()
    return encode

def set_lr(opt, frac, base=1e-3):
    # cosine decay driven by elapsed fraction of the time budget
    lr = base * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(frac, 1.0))))
    for g in opt.param_groups: g['lr'] = lr

def train(X, seed, time_budget_s):
    t_entry = time.time(); torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); pred = nn.Sequential(nn.Linear(EMB_DIM, 64), nn.GELU(), nn.Linear(64, EMB_DIM))
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X); lam = 0.05; t0 = t_entry; budget = time_budget_s * 0.8
    ones = torch.ones(256, 64)
    while True:
        el = time.time() - t0
        if el >= budget: break
        set_lr(opt, el / budget)
        b = Xt[torch.randint(0, len(Xt), (256,), generator=gen)]
        zt = enc(pack(b, ones))                                   # clean target (same distribution as encode())
        za = enc(pack(deform(b, gen), up(rand_keep(256, 4, gen)))) # two deformed + masked contexts
        zb = enc(pack(deform(b, gen), up(rand_keep(256, 4, gen))))
        loss_pred = F.mse_loss(pred(za), zt) + F.mse_loss(pred(zb), zt)
        loss = (1 - lam) * loss_pred + lam * (sigreg(zt) + 0.5 * (sigreg(za) + sigreg(zb))) / 2
        opt.zero_grad(); loss.backward(); opt.step()
    return make_encode(enc)
