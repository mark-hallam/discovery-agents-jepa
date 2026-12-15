# IDEA: Assumption dropped: "the nuisance to be invariant to is masking plus a 1-pixel shift". Handwriting varies by slant, size and rotation, so the context is a randomly AFFINE-warped (rotate/scale/shear/sub-pixel translate) and masked view, and it must predict the latent of the clean, unwarped image; this teaches writer-style invariance, the class-level invariance a 10-shot probe needs.
# TAGS: views, masking, target-encoder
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

def pack(img, mask):
    return torch.cat([img * mask, mask], 1)

def clean(x):
    return torch.cat([x, torch.ones_like(x)], 1)

def make_encode(enc):
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32))
            return enc(clean(x)).numpy()
    return encode

def set_lr(opt, frac, base=1e-3):
    # cosine decay driven by elapsed fraction of the time budget
    lr = base * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(frac, 1.0))))
    for g in opt.param_groups: g['lr'] = lr * g.get('lr_mult', 1.0)

def affine(x, gen, rot=0.26, scl=0.15, shr=0.20, tr=0.19):
    # per-sample random affine warp of 8x8 images (bilinear, zero padding). tr is in grid units (0.25 = 1 px)
    B = x.shape[0]
    u = lambda a: (torch.rand(B, generator=gen) * 2 - 1) * a
    th, sh = u(rot), u(shr); sx, sy = 1 + u(scl), 1 + u(scl)
    c, s = torch.cos(th), torch.sin(th)
    theta = torch.stack([torch.stack([sx * c, -sy * s + sh * sx * c, u(tr)], 1),
                         torch.stack([sx * s,  sy * c + sh * sx * s, u(tr)], 1)], 1)   # (B, 2, 3)
    grid = F.affine_grid(theta, (B, 1, 8, 8), align_corners=False)
    return F.grid_sample(x.view(B, 1, 8, 8), grid, mode='bilinear', padding_mode='zeros', align_corners=False).reshape(B, 64)

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
    def forward(self, v): return self.net(v)

def train(X, seed, time_budget_s):
    t0 = time.time()
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); pred = nn.Sequential(nn.Linear(EMB_DIM, 64), nn.GELU(), nn.Linear(64, EMB_DIM))
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X); lam = 0.05; budget = time_budget_s * 0.85
    B = 256; ones = torch.ones(B, 64)
    while True:
        frac = (time.time() - t0) / budget
        if frac >= 1: break
        set_lr(opt, frac)
        b = Xt[torch.randint(0, len(Xt), (B,), generator=gen)]
        zt = enc(pack(b, ones))                                    # clean, unwarped target latent
        za = enc(pack(affine(b, gen), up(rand_keep(B, 4, gen))))   # warped + masked context
        zb = enc(pack(affine(b, gen), up(rand_keep(B, 4, gen))))
        zc = enc(pack(affine(b, gen), ones))                       # warped, unmasked context
        loss_pred = F.mse_loss(pred(za), zt) + F.mse_loss(pred(zb), zt) + 0.5 * F.mse_loss(pred(zc), zt)
        loss = (1 - lam) * loss_pred + lam * (sigreg(zt) + 0.5 * (sigreg(za) + sigreg(zb))) / 2
        opt.zero_grad(); loss.backward(); opt.step()
    return make_encode(enc)
