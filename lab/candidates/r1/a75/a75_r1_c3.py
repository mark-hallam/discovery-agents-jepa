# IDEA: Replace the MLP encoder with a small conv net (image + mask as 2 channels, stride-2 to 4x4, then a linear head) so the encoder has a translation-aware inductive bias that suits shifted digits; at encode time average embeddings over the 9 one-pixel shifts of each image to match the training views.
# TAGS: architecture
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

def shift_batch(x, gen):
    # per-sample random shift by up to 1 pixel (zero padded), vectorised
    B = x.shape[0]
    img = F.pad(x.view(B, 8, 8), (1, 1, 1, 1))                  # (B,10,10)
    dx = torch.randint(0, 3, (B,), generator=gen); dy = torch.randint(0, 3, (B,), generator=gen)
    ar = torch.arange(8)
    rows = (dy[:, None] + ar[None, :])                           # (B,8)
    cols = (dx[:, None] + ar[None, :])
    out = img[torch.arange(B)[:, None, None], rows[:, :, None], cols[:, None, :]]
    return out.reshape(B, 64)

def patch_mask(B, n_drop, gen):
    # n_drop: (B,) number of 2x2 patches (of 16) to drop per sample
    r = torch.rand(B, 16, generator=gen).argsort(1).argsort(1)   # random rank per patch
    keep = (r >= n_drop[:, None]).float()
    return keep.view(B, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3).reshape(B, 64)

def make_view(x, gen, n_drop):
    xs = shift_batch(x, gen)
    m = patch_mask(x.shape[0], n_drop, gen)
    return torch.cat([xs * m, m], 1)

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(2, 32, 3, padding=1), nn.GELU(),
            nn.Conv2d(32, 64, 3, padding=1, stride=2), nn.GELU(),
            nn.Conv2d(64, 64, 3, padding=1), nn.GELU())
        self.head = nn.Sequential(nn.Linear(64 * 16, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
    def forward(self, v):
        B = v.shape[0]
        h = self.conv(v.view(B, 2, 8, 8))
        return self.head(h.reshape(B, -1))

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); pred = nn.Sequential(nn.Linear(EMB_DIM, 64), nn.GELU(), nn.Linear(64, EMB_DIM))
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(np.ascontiguousarray(X, dtype=np.float32)); lam = 0.05; t0 = time.time()
    B = 256
    while time.time() - t0 < time_budget_s * 0.8:
        b = Xt[torch.randint(0, len(Xt), (B,), generator=gen)]
        nd = torch.full((B,), 4, dtype=torch.long)
        za, zb = enc(make_view(b, gen, nd)), enc(make_view(b, gen, nd))
        loss_pred = F.mse_loss(pred(za), zb) + F.mse_loss(pred(zb), za)
        loss = (1 - lam) * loss_pred + lam * (sigreg(za) + sigreg(zb)) / 2
        opt.zero_grad(); loss.backward(); opt.step()
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32)); M = x.shape[0]
            img = F.pad(x.view(M, 8, 8), (1, 1, 1, 1))
            out = 0
            for dy in range(3):
                for dx in range(3):
                    xs = img[:, dy:dy + 8, dx:dx + 8].reshape(M, 64)
                    out = out + enc(torch.cat([xs, torch.ones_like(xs)], 1))
            return (out / 9).numpy()
    return encode
