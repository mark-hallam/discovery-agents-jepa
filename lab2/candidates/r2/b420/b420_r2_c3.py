# IDEA: I-JEPA-style structured context masks: instead of only scattered random patch drops, half of the context views keep one contiguous block (a half, a 3x3-patch corner block, or a center-plus-band) of the digit and must predict the clean-image embedding, which demands semantic completion of whole missing strokes rather than interpolation. encode() averages the learned embedding over the 9 one-pixel shifts of the clean image (test-time view averaging), matching the shift-augmented training targets and reducing embedding noise for the 10-shot probe.
# TAGS: masking, views, other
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
    allv = torch.stack([img[:, 0, dy:dy + 8, dx:dx + 8] for dy in range(3) for dx in range(3)], 0)  # (9,B,8,8)
    idx = torch.randint(0, 9, (B,), generator=gen)
    return allv[idx, torch.arange(B)]                      # (B,8,8)

def patch_mask(B, n_drop, gen):
    # n_drop: int or (B,) tensor; drops that many of the 16 2x2 patches per sample (vectorised)
    rank = torch.rand(B, 16, generator=gen).argsort(1).argsort(1)
    if not torch.is_tensor(n_drop): n_drop = torch.full((B,), n_drop)
    keep = (rank >= n_drop.view(B, 1)).float()
    return keep.view(B, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3).view(B, 8, 8)

def _block_keeps():
    ks = []
    g = torch.zeros(4, 4)
    for r0, r1, c0, c1 in [(0, 2, 0, 4), (2, 4, 0, 4), (0, 4, 0, 2), (0, 4, 2, 4)]:   # halves
        k = g.clone(); k[r0:r1, c0:c1] = 1; ks.append(k)
    for r0 in (0, 1):                                                                 # 3x3 corner blocks
        for c0 in (0, 1):
            k = g.clone(); k[r0:r0 + 3, c0:c0 + 3] = 1; ks.append(k)
    for i in range(4):                                                                # crosses: one full row plus one full column
        k = g.clone(); k[i, :] = 1; k[:, i] = 1; ks.append(k)
    return torch.stack(ks).view(-1, 16)
BLOCKS = _block_keeps()

def block_mask(B, gen):
    idx = torch.randint(0, BLOCKS.shape[0], (B,), generator=gen)
    keep = BLOCKS[idx]
    # randomly drop 0-2 further patches inside the kept block
    extra = (torch.rand(B, 16, generator=gen) < 0.1).float()
    keep = keep * (1 - extra)
    return keep.view(B, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3).view(B, 8, 8)

def ctx_view(x, gen):
    B = x.shape[0]
    img = shift(x, gen)
    rnd = patch_mask(B, torch.randint(4, 11, (B,), generator=gen), gen)
    blk = block_mask(B, gen)
    use_blk = (torch.rand(B, generator=gen) < 0.5).float().view(B, 1, 1)
    mask = use_blk * blk + (1 - use_blk) * rnd
    return torch.cat([(img * mask).reshape(B, 64), mask.reshape(B, 64)], 1)

def make_view(x, gen, n_drop=4):
    B = x.shape[0]
    img = shift(x, gen); mask = patch_mask(B, n_drop, gen)
    return torch.cat([(img * mask).reshape(B, 64), mask.reshape(B, 64)], 1)

def set_lr(opt, base, frac, warm=0.03):
    lr = base * (frac / warm if frac < warm else 0.5 * (1 + math.cos(math.pi * min(1.0, (frac - warm) / (1 - warm)))) * 0.98 + 0.02)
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
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=2e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X); lam = 0.05; t0 = time.time(); T = time_budget_s * 0.85; B = 256
    while True:
        frac = (time.time() - t0) / T
        if frac >= 1: break
        set_lr(opt, 2e-3, frac)
        b = Xt[torch.randint(0, len(Xt), (B,), generator=gen)]
        zt = enc(make_view(b, gen, 0))                      # clean target view (shift only, mask all ones)
        zc1 = enc(ctx_view(b, gen))
        zc2 = enc(ctx_view(b, gen))
        loss_pred = (F.mse_loss(pred(zc1), zt) + F.mse_loss(pred(zc2), zt)) / 2
        loss = (1 - lam) * loss_pred + lam * (2 * sigreg(zt) + sigreg(zc1) + sigreg(zc2)) / 4
        opt.zero_grad(); loss.backward(); opt.step()
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32)); M = x.shape[0]
            img = F.pad(x.view(M, 1, 8, 8), (1, 1, 1, 1))
            z = 0.
            for dy in range(3):
                for dx in range(3):
                    xs = img[:, 0, dy:dy + 8, dx:dx + 8].reshape(M, 64)
                    w = 2.0 if (dy == 1 and dx == 1) else 1.0
                    z = z + w * enc(torch.cat([xs, torch.ones_like(xs)], 1))
            return (z / 10.0).numpy()
    return encode
