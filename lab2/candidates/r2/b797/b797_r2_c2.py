# IDEA: Drop the assumption that the encoder is a fully connected MLP on flattened pixels. The nuisances here (1-pixel shifts, missing 2x2 patches) are local and translational, so a small convolutional encoder (weight-shared local stroke detectors, then a linear head to 16-d) gives the latent predictor a far better inductive bias than an MLP that must learn every shifted stroke separately; trained with the clean-target JEPA objective.
# TAGS: architecture, views, target-encoder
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
    return patches[torch.arange(B), :, idx]

def rand_mask(B, lo, hi, gen):
    # (B,64) 0/1 pixel mask dropping between lo and hi of the 16 2x2 patches per row
    rank = torch.rand(B, 16, generator=gen).argsort(1).argsort(1)
    k = torch.randint(lo, hi + 1, (B, 1), generator=gen)
    keep = (rank >= k).float()
    return keep.view(B, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3).reshape(B, 64)

def pack(img, mask):
    return torch.cat([img * mask, mask], 1)

def set_lr(opt, frac, base=1e-3, warm=0.03):
    lr = base * (frac / warm if frac < warm else 0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(1.0, (frac - warm) / (1 - warm)))))
    for g in opt.param_groups: g['lr'] = lr

class Encoder(nn.Module):
    # input (B,128) = [masked image, mask] -> 2-channel 8x8 -> two weight-shared 3x3 conv layers
    # (implemented as unfold + matmul, much faster than Conv2d on one CPU thread) -> 16-d
    def __init__(self):
        super().__init__()
        self.c1 = nn.Linear(2 * 9, 24)                  # 3x3 conv, 2 -> 24 channels, stride 1
        self.c2 = nn.Linear(24 * 9, 48)                 # 3x3 conv, 24 -> 48 channels, stride 2
        self.head = nn.Sequential(nn.Linear(48 * 16, 128), nn.GELU(), nn.Linear(128, EMB_DIM))
    def forward(self, v):
        B = v.shape[0]
        p = F.unfold(v.view(B, 2, 8, 8), 3, padding=1).transpose(1, 2)              # (B,64,18)
        h = F.gelu(self.c1(p)).transpose(1, 2).reshape(B, 24, 8, 8)
        p = F.unfold(h, 3, padding=1, stride=2).transpose(1, 2)                     # (B,16,216)
        h = F.gelu(self.c2(p))                                                      # (B,16,48)
        return self.head(h.reshape(B, -1))

def make_encode(enc):
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32))
            out = [enc(pack(c, torch.ones_like(c))) for c in torch.split(x, 512)]
            return torch.cat(out).numpy()
    return encode

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    t0 = time.time()
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); pred = nn.Sequential(nn.Linear(EMB_DIM, 64), nn.GELU(), nn.Linear(64, EMB_DIM))
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X.astype(np.float32)); lam = 0.05; T = time_budget_s * 0.85
    B = 128; ones = torch.ones(B, 64)
    while True:
        frac = (time.time() - t0) / T
        if frac >= 1: break
        set_lr(opt, frac, base=2e-3)
        b = Xt[torch.randint(0, len(Xt), (B,), generator=gen)]
        zt = enc(pack(b, ones))                                          # clean target
        za = enc(pack(shift(b, gen), rand_mask(B, 4, 8, gen)))           # masked/shifted contexts
        zb = enc(pack(shift(b, gen), rand_mask(B, 4, 8, gen)))
        loss_pred = F.mse_loss(pred(za), zt) + F.mse_loss(pred(zb), zt)
        reg = sigreg(zt) + 0.25 * (sigreg(za) + sigreg(zb))
        loss = (1 - lam) * loss_pred + lam * reg
        opt.zero_grad(); loss.backward(); opt.step()
    return make_encode(enc)
