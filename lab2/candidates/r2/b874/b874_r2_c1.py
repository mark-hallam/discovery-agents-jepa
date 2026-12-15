# IDEA: Drop the assumption that the encoder is a pixel MLP. Shift and patch masking are spatial nuisances, so borrow the convolution + pooling prior from signal processing: a shared 3x3 conv front end (image + mask channels) with 2x2 pooling and a global max, feeding the MLP head, trained with clean-target JEPA (masked, shifted contexts predict the clean image's latent, SIGReg on clean latents).
# TAGS: architecture, views, objective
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

def shift(x, gen):
    # per-sample random shift by up to 1 pixel (vectorised)
    B = x.shape[0]
    img = F.pad(x.view(B, 1, 8, 8), (1, 1, 1, 1))
    patches = img.unfold(2, 8, 1).unfold(3, 8, 1).reshape(B, 9, 64)
    idx = torch.randint(0, 9, (B,), generator=gen)
    return patches[torch.arange(B), idx]

def all_shifts(x):
    # (B,64) -> (B,9,64): the 9 one-pixel shifts of each image
    B = x.shape[0]
    img = F.pad(x.view(B, 1, 8, 8), (1, 1, 1, 1))
    return img.unfold(2, 8, 1).unfold(3, 8, 1).reshape(B, 9, 64)

def patch_mask(B, gen, n_drop):
    r = torch.rand(B, 16, generator=gen)
    keep = (r.argsort(1).argsort(1) >= n_drop).float()
    return keep.view(B, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3).reshape(B, 64)

def make_view(x, gen, n_drop=4, do_shift=True):
    B = x.shape[0]
    img = shift(x, gen) if do_shift else x
    mask = patch_mask(B, gen, n_drop) if n_drop > 0 else torch.ones(B, 64)
    return torch.cat([img * mask, mask], 1)

def clean(x):
    return torch.cat([x, torch.ones_like(x)], 1)

def set_lr(opt, frac, base=1e-3):
    lr = base * min(1.0, frac / 0.03) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(frac, 1.0))))
    for g in opt.param_groups: g['lr'] = lr

class Encoder(nn.Module):
    # input (B,128) = 64 pixels + 64 mask -> 2-channel 8x8. One conv layer of local stroke
    # detectors, then 2x2 pooling (small-shift tolerance), then an MLP head.
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(2, 24, 3, padding=1)
        self.fc = nn.Sequential(nn.Linear(24 * 16 + 24, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
    def forward(self, v):
        B = v.shape[0]
        h = F.gelu(self.conv(v.view(B, 2, 8, 8)))
        p = F.avg_pool2d(h, 2).reshape(B, -1)            # 4x4 layout
        g = h.amax((2, 3))                               # global, shift-invariant max response
        return self.fc(torch.cat([p, g], 1))

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    torch.set_num_threads(1)
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); pred = nn.Sequential(nn.Linear(EMB_DIM, 64), nn.GELU(), nn.Linear(64, EMB_DIM))
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X.astype(np.float32)); lam = 0.05; t0 = time.time(); budget = time_budget_s * 0.8
    while True:
        frac = (time.time() - t0) / budget
        if frac >= 1.0: break
        set_lr(opt, frac, base=1.5e-3)
        b = Xt[torch.randint(0, len(Xt), (192,), generator=gen)]
        zt = enc(clean(b))
        za = enc(make_view(b, gen, n_drop=6)); zb = enc(make_view(b, gen, n_drop=6))
        loss_pred = F.mse_loss(pred(za), zt) + F.mse_loss(pred(zb), zt)
        loss_reg = sigreg(zt) + 0.25 * (sigreg(za) + sigreg(zb))
        loss = (1 - lam) * loss_pred + lam * loss_reg
        opt.zero_grad(); loss.backward(); opt.step()
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            out = [enc(clean(c)) for c in torch.from_numpy(Xnp.astype(np.float32)).split(1024)]
            return torch.cat(out).numpy()
    return encode
