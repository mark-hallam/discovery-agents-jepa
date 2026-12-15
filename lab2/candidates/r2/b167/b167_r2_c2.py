# IDEA: Drop the assumption that all 16 dimensions should matter equally (isotropy hands a 100-label probe 16 equally loud axes, noise included; PCA does not). Nested dropout from rate-distortion coding; the predictor must predict the clean image's latent from a random PREFIX of the masked view's code, so dimensions become ordered by how much predictable content they carry, and encode() emits them with a fixed decaying gain (k^-1/2, not fitted to data).
# TAGS: objective, predictor, regularizer, masking
import time, math, numpy as np, torch, torch.nn as nn, torch.nn.functional as F

EMB_DIM = 16

def shift(x, gen):
    # per-sample random shift by up to 1 pixel (vectorised)
    B = x.shape[0]
    img = F.pad(x.view(B, 8, 8), (1, 1, 1, 1))
    win = img.unfold(1, 8, 1).unfold(2, 8, 1)          # (B,3,3,8,8)
    dy = torch.randint(0, 3, (B,), generator=gen); dx = torch.randint(0, 3, (B,), generator=gen)
    return win[torch.arange(B), dy, dx].reshape(B, 64)

def mask_view(img, gen, lo, hi):
    # drop between lo and hi (inclusive) of the 16 2x2 patches, per sample; append mask channel
    B = img.shape[0]
    rank = torch.rand(B, 16, generator=gen).argsort(1).argsort(1)
    n_drop = torch.randint(lo, hi + 1, (B, 1), generator=gen)
    keep = (rank >= n_drop).float()
    mask = keep.view(B, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3).reshape(B, 64)
    return torch.cat([img * mask, mask], 1)

def clean_view(img):
    return torch.cat([img, torch.ones_like(img)], 1)

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
    def forward(self, v): return self.net(v)

def set_lr(opt, frac, base=1e-3):
    lr = base * max(0.05, 0.5 * (1 + math.cos(math.pi * min(1.0, frac))))
    for g in opt.param_groups: g['lr'] = lr

def cov_reg(z):
    # second-moment-only anti-collapse: unit variance, decorrelated (no Gaussianity demanded)
    z = z - z.mean(0)
    std = torch.sqrt(z.var(0) + 1e-4)
    var_loss = F.relu(1.0 - std).mean() + 0.1 * (std - 1.0).pow(2).mean()
    c = (z.t() @ z) / (z.shape[0] - 1)
    off = c - torch.diag(torch.diag(c))
    return var_loss + off.pow(2).sum() / z.shape[1]

GAIN = torch.arange(1, EMB_DIM + 1).float().pow(-0.5)       # fixed, data-independent spectrum

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder()
    # predictor sees the truncated code plus the truncation mask
    pred = nn.Sequential(nn.Linear(2 * EMB_DIM, 128), nn.GELU(), nn.Linear(128, EMB_DIM))
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X.astype(np.float32)); t0 = time.time(); T = time_budget_s * 0.8; B = 256
    ar = torch.arange(EMB_DIM).view(1, EMB_DIM)
    while True:
        el = time.time() - t0
        if el >= T: break
        frac = el / T
        set_lr(opt, frac)
        b = Xt[torch.randint(0, len(Xt), (B,), generator=gen)]
        vc = mask_view(shift(b, gen), gen, 2, 8)            # masked context
        vt = clean_view(shift(b, gen))                      # clean target, independent shift
        z = enc(torch.cat([vc, vt], 0)); zc, zt = z[:B], z[B:]
        # prefix length k: geometric-ish (short prefixes often), a quarter of samples use the full code
        k = torch.randint(1, EMB_DIM + 1, (B, 1), generator=gen)
        k = torch.minimum(k, torch.randint(1, EMB_DIM + 1, (B, 1), generator=gen))
        full = torch.rand(B, 1, generator=gen) < 0.25
        k = torch.where(full, torch.full_like(k, EMB_DIM), k)
        m = (ar < k).float()
        p = pred(torch.cat([zc * m, m], 1))
        # prefix codes are scored on the whole target: early dims must carry the most target-relevant content
        loss_pred = F.mse_loss(p, zt)
        loss = loss_pred + 1.0 * (cov_reg(zc) + cov_reg(zt))
        opt.zero_grad(); loss.backward(); opt.step()
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32))
            return (enc(clean_view(x)) * GAIN).numpy()
    return encode
