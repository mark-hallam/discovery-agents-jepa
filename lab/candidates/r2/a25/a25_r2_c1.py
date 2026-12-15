# IDEA: Build on the best round-1 recipe (masked+shifted context predicts the latent of the CLEAN image, the exact test-time input) and add three variance reducers: two contexts per clean target with per-sample mask counts 1-7, cosine LR over the full budget, Polyak (EMA) weights of the encoder at encode time, and a deterministic test-time ensemble that averages the embedding over the clean image and its 8 one-pixel shifts. Lower-variance features should help most in the 10-shot probe.
# TAGS: views, optimisation, data-use, other
import time, math, copy, numpy as np, torch, torch.nn as nn, torch.nn.functional as F

EMB_DIM = 16

def sigreg(z, n_dirs=64, n_t=17):
    # Epps-Pulley statistic of random 1-D projections against N(0,1)
    D = z.shape[1]
    A = torch.randn(D, n_dirs, device=z.device); A = A / A.norm(dim=0, keepdim=True)
    p = z @ A                                     # (N, n_dirs)
    t = torch.linspace(-5, 5, n_t, device=z.device)
    pt = p.unsqueeze(-1) * t                      # (N, n_dirs, n_t)
    re = torch.cos(pt).mean(0); im = torch.sin(pt).mean(0)
    target = torch.exp(-0.5 * t ** 2)
    err = (re - target) ** 2 + im ** 2
    w = torch.exp(-0.5 * t ** 2)
    return torch.trapezoid(err * w, t, dim=-1).mean() * z.shape[0]

def shift_imgs(x, dx, dy):
    # x: (B,64); dx, dy: (B,) long in {0,1,2} (1 = no shift). Zero-padded per-sample shift.
    B = x.shape[0]
    imgp = F.pad(x.view(B, 8, 8), (1, 1, 1, 1))
    ar = torch.arange(8)
    rows = (dy[:, None] + ar)[:, :, None]; cols = (dx[:, None] + ar)[:, None, :]
    return imgp[torch.arange(B)[:, None, None], rows, cols].reshape(B, 64)

def apply_mask(img, gen, drop):
    # img: (B,64). Drop `drop` (int or (B,) tensor) of 16 2x2 patches per sample. Returns (B,128) view.
    B = img.shape[0]
    rank = torch.rand(B, 16, generator=gen).argsort(1).argsort(1)
    if not torch.is_tensor(drop): drop = torch.full((B,), int(drop))
    keep = (rank >= drop[:, None]).float()
    mask = keep.view(B, 4, 4).repeat_interleave(2, 1).repeat_interleave(2, 2).reshape(B, 64)
    return torch.cat([img * mask, mask], 1)

def clean_view(x):
    return torch.cat([x, torch.ones_like(x)], 1)

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
    def forward(self, v): return self.net(v)

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    t0 = time.time()
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); pred = nn.Sequential(nn.Linear(EMB_DIM, 64), nn.GELU(), nn.Linear(64, EMB_DIM))
    ema = copy.deepcopy(enc); [p.requires_grad_(False) for p in ema.parameters()]
    base_lr = 1e-3
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=base_lr, weight_decay=1e-4)
    Xt = torch.from_numpy(np.asarray(X, dtype=np.float32)); lam = 0.05; steps = 0; B = 256
    T = time_budget_s * 0.82
    while True:
        el = time.time() - t0
        if el > T: break
        for g in opt.param_groups:
            g['lr'] = base_lr * min(1.0, (steps + 1) / 50) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * el / T)))
        b = Xt[torch.randint(0, len(Xt), (B,), generator=gen)]
        ctx = []
        for _ in range(2):
            d = torch.randint(0, 3, (2, B), generator=gen)
            drop = torch.randint(1, 8, (B,), generator=gen)
            ctx.append(apply_mask(shift_imgs(b, d[0], d[1]), gen, drop))
        V = torch.cat(ctx + [clean_view(b)], 0)
        Z = enc(V); z1, z2, zt = Z[:B], Z[B:2 * B], Z[2 * B:]
        P = pred(torch.cat([z1, z2], 0))
        loss_pred = F.mse_loss(P, torch.cat([zt, zt], 0))
        loss = (1 - lam) * loss_pred + lam * (sigreg(z1) + sigreg(z2) + sigreg(zt)) / 3
        opt.zero_grad(); loss.backward(); opt.step(); steps += 1
        m = min(0.99, 1 - 1 / (steps + 1))
        with torch.no_grad():
            for pe, p in zip(ema.parameters(), enc.parameters()): pe.mul_(m).add_(p, alpha=1 - m)
    ema.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(np.asarray(Xnp, dtype=np.float32)); M = x.shape[0]
            z = ema(clean_view(x)) * 2.0          # unshifted clean image weighted double
            w = 2.0
            for dx in range(3):
                for dy in range(3):
                    if dx == 1 and dy == 1: continue
                    xs = shift_imgs(x, torch.full((M,), dx), torch.full((M,), dy))
                    z = z + ema(clean_view(xs)); w += 1.0
            return (z / w).numpy()
    return encode
