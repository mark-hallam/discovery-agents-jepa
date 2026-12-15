# IDEA: Rearrange the views I-JEPA style: the context drops one contiguous 4x4-pixel quadrant (or 2 random patches), the target is the clean shifted image, and the predictor is told which patches are missing (16-d keep vector concatenated to its input), so it predicts the latent of the missing part instead of learning blind invariance. Wall-clock training with warmup+cosine LR.
# TAGS: predictor, masking, views, optimisation
import time, math, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
try:
    import torch._dynamo  # optimizer.step() lazily imports this; load it outside the timed budget
except Exception:
    pass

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
    # Per-image random shift by up to 1 pixel (vectorised).
    B = x.shape[0]
    img = F.pad(x.view(B, 8, 8), (1, 1, 1, 1))
    dx = torch.randint(0, 3, (B,), generator=gen); dy = torch.randint(0, 3, (B,), generator=gen)
    ar = torch.arange(8)
    rows = dy[:, None] + ar[None, :]; cols = dx[:, None] + ar[None, :]
    return img[torch.arange(B)[:, None, None], rows[:, :, None], cols[:, None, :]].reshape(B, 64)

def patch_mask(B, n_drop, gen):
    keep = (torch.rand(B, 16, generator=gen).argsort(1) >= n_drop).float()
    return keep, keep.view(B, 4, 4).repeat_interleave(2, 1).repeat_interleave(2, 2).reshape(B, 64)

def view(img, mask):
    return torch.cat([img * mask, mask], 1)

class Encoder(nn.Module):
    def __init__(self, out=EMB_DIM):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, out))
    def forward(self, v): return self.net(v)

def lr_at(frac, base_lr, warm=0.05):
    lr = base_lr * (frac / warm if frac < warm else 0.5 * (1 + math.cos(math.pi * (frac - warm) / (1 - warm))))
    return max(lr, 1e-5)

def shift_avg_encode(enc, x):
    # Average the embedding over the 9 one-pixel shifts, blended with the centred view.
    B = x.shape[0]; img = F.pad(x.view(B, 1, 8, 8), (1, 1, 1, 1)); zs = []
    for dy in range(3):
        for dx in range(3):
            xi = img[:, :, dy:dy + 8, dx:dx + 8].reshape(B, 64)
            zs.append(enc(torch.cat([xi, torch.ones_like(xi)], 1)))
    return 0.5 * enc(torch.cat([x, torch.ones_like(x)], 1)) + 0.5 * torch.stack(zs).mean(0)

QUADS = []
for qy in range(2):
    for qx in range(2):
        k = torch.ones(4, 4); k[2 * qy:2 * qy + 2, 2 * qx:2 * qx + 2] = 0; QUADS.append(k.reshape(16))
QUADS = torch.stack(QUADS)

def context_mask(B, gen):
    # Half the images lose one 4x4-pixel quadrant (a contiguous block to predict), half lose 2 random 2x2 patches.
    keep_r, _ = patch_mask(B, 2, gen)
    keep_q = QUADS[torch.randint(0, 4, (B,), generator=gen)]
    use_q = (torch.rand(B, 1, generator=gen) < 0.5).float()
    keep = use_q * keep_q + (1 - use_q) * keep_r
    return keep, keep.view(B, 4, 4).repeat_interleave(2, 1).repeat_interleave(2, 2).reshape(B, 64)

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); pred = nn.Sequential(nn.Linear(EMB_DIM + 16, 128), nn.GELU(), nn.Linear(128, EMB_DIM))
    params = list(enc.parameters()) + list(pred.parameters())
    base_lr = 1e-3
    opt = torch.optim.AdamW(params, lr=base_lr, weight_decay=1e-4)
    Xt = torch.from_numpy(np.ascontiguousarray(X, dtype=np.float32)); lam = 0.05
    t0 = time.time(); steps = 0; budget = time_budget_s * 0.85
    while True:
        frac = (time.time() - t0) / budget
        if frac >= 1.0: break
        for g in opt.param_groups: g['lr'] = lr_at(frac, base_lr)
        b = Xt[torch.randint(0, len(Xt), (256,), generator=gen)]
        B = b.shape[0]
        keep, m = context_mask(B, gen)
        xs = shift(b, gen)
        zc = enc(view(xs, m))                                 # context: same shift, part missing
        xt = shift(b, gen); zt = enc(view(xt, torch.ones_like(xt)))   # target: clean (like encode())
        loss_pred = F.mse_loss(pred(torch.cat([zc, keep], 1)), zt)
        loss = (1 - lam) * loss_pred + lam * (sigreg(zc) + sigreg(zt)) / 2
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(params, 5.0); opt.step(); steps += 1
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(np.asarray(Xnp, dtype=np.float32))
            v = torch.cat([x, torch.ones_like(x)], 1)
            return np.nan_to_num(enc(v).numpy())
    return encode
