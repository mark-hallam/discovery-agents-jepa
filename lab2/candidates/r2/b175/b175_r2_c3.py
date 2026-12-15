# IDEA: Discriminative latent prediction: the predictor's output for a masked, shifted context must not only be close to the clean image's embedding (MSE) but also identify it among all other clean embeddings in the batch (softmax over negative squared latent distances). Plain MSE+SIGReg lets the encoder discard instance detail; the identification term forces the 16 dims to keep as much image information as PCA does while staying invariant to masking and shift.
# TAGS: objective, regularizer, views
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

def shift_bank(Xt):
    # all 9 one-pixel shifts of every image: (9, N, 64). Pure augmentation, nothing fitted.
    img = F.pad(Xt.view(-1, 1, 8, 8), (1, 1, 1, 1))
    return torch.stack([img[:, :, dy:dy + 8, dx:dx + 8].reshape(-1, 64) for dy in range(3) for dx in range(3)])

def patch_mask(B, lo, hi, gen):
    # drop lo..hi of 16 2x2 patches per sample (vectorised) -> (B,64) 0/1 pixel mask
    rank = torch.rand(B, 16, generator=gen).argsort(1).argsort(1)
    n_drop = torch.randint(lo, hi + 1, (B, 1), generator=gen)
    keep = (rank >= n_drop).float()
    return keep.view(B, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3).reshape(B, 64)

def masked_view(img, mask):
    return torch.cat([img * mask, mask], 1)

def clean_view(x):
    return torch.cat([x, torch.ones_like(x)], 1)

def cosine_lr(opt, base, frac):
    lr = base * min(1.0, frac / 0.03 + 0.05) * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(1.0, frac))))
    for g in opt.param_groups: g['lr'] = lr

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
            return enc(clean_view(x)).numpy()
    return encode

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    T0 = time.time(); torch.set_num_threads(1)
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); pred = nn.Sequential(nn.Linear(EMB_DIM, 64), nn.GELU(), nn.Linear(64, EMB_DIM))
    base_lr = 2e-3
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=base_lr, weight_decay=1e-4)
    Xt = torch.from_numpy(X.astype(np.float32)); N = len(Xt); bank = shift_bank(Xt)
    lam = 0.05; B = 256; tau = 2.0; beta = 0.3; labels = torch.arange(B)
    t0 = T0; horizon = time_budget_s * 0.75
    while True:
        frac = (time.time() - t0) / horizon
        if frac >= 1.0: break
        cosine_lr(opt, base_lr, frac)
        idx = torch.randperm(N, generator=gen)[:B]                  # distinct images, so batch negatives are real negatives
        zt = enc(clean_view(Xt[idx]))
        loss_pred = 0.0; loss_id = 0.0; reg = sigreg(zt)
        for _ in range(2):
            img = bank[torch.randint(0, 9, (B,), generator=gen), idx]
            zc = enc(masked_view(img, patch_mask(B, 3, 8, gen)))
            p = pred(zc)
            loss_pred = loss_pred + F.mse_loss(p, zt) / 2
            d2 = torch.cdist(p, zt).pow(2)                          # (B,B) squared latent distances; SIGReg fixes the scale
            loss_id = loss_id + F.cross_entropy(-d2 / tau, labels) / 2
            reg = reg + 0.5 * sigreg(zc)
        loss = (1 - lam) * (loss_pred + beta * loss_id) + lam * reg / 2
        opt.zero_grad(); loss.backward(); opt.step()
    return make_encode(enc)
