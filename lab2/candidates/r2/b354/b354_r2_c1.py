# IDEA: Merge the two strongest round-1 lineages: heavily masked, shifted contexts predict the embedding of a CLEAN image (probe-time distribution, SIGReg on clean embeddings), and with prob 0.4 that clean target is a shift-tolerant (tangent-distance style) pixel nearest neighbour of the image instead of itself, so invariance spans writers as well as masks.
# TAGS: views, data-use, objective, optimisation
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

def all_shifts(x):
    # x: (B,64) -> (B,9,64): every shift by up to 1 pixel (index 4 = no shift)
    B = x.shape[0]
    img = F.pad(x.view(B, 8, 8), (1, 1, 1, 1))
    return torch.stack([img[:, dy:dy + 8, dx:dx + 8].reshape(B, 64) for dy in range(3) for dx in range(3)], 1)

def shift(x, gen):
    B = x.shape[0]
    s = torch.randint(0, 9, (B,), generator=gen)
    return all_shifts(x)[torch.arange(B), s]

def apply_keep(img, keep):
    # img (B,64), keep (B,16) over 2x2 patches -> view (B,128) = [masked pixels, mask]
    B = img.shape[0]
    mask = keep.view(B, 4, 4).repeat_interleave(2, 1).repeat_interleave(2, 2).reshape(B, 64)
    return torch.cat([img * mask, mask], 1)

def random_keep(B, gen, lo, hi):
    rank = torch.rand(B, 16, generator=gen).argsort(1).argsort(1)
    k = torch.randint(lo, hi + 1, (B, 1), generator=gen)
    return (rank >= k).float()

def make_view(x, gen, lo=3, hi=9):
    return apply_keep(shift(x, gen), random_keep(x.shape[0], gen, lo, hi))

def clean_view(x):
    return torch.cat([x, torch.ones_like(x)], 1)

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
    def forward(self, v): return self.net(v)

def set_lr(opt, frac, base=1e-3):
    # short warmup then cosine decay, driven by the fraction of the time budget used
    lr = base * min(1.0, frac / 0.03 + 0.05) * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(frac, 1.0))))
    for g in opt.param_groups: g['lr'] = lr

def make_encode(enc):
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            return enc(clean_view(torch.from_numpy(Xnp.astype(np.float32)))).numpy()
    return encode

def shift_tolerant_knn(Xt, K):
    # d(i,j) = min over 9 shifts s of ||shift_s(x_i) - x_j||, computed in row blocks
    N = len(Xt); S = all_shifts(Xt)                      # (N,9,64)
    nbr = torch.empty(N, K, dtype=torch.long)
    for i0 in range(0, N, 256):
        blk = S[i0:i0 + 256]                             # (b,9,64)
        d = torch.cdist(blk.reshape(-1, 64), Xt).view(blk.shape[0], 9, N).min(1).values
        d[torch.arange(blk.shape[0]), torch.arange(i0, i0 + blk.shape[0])] = float('inf')
        nbr[i0:i0 + 256] = d.topk(K, largest=False).indices
    return nbr

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    t0 = time.time(); T = time_budget_s * 0.75
    enc = Encoder(); pred = nn.Sequential(nn.Linear(EMB_DIM, 64), nn.GELU(), nn.Linear(64, EMB_DIM))
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X); N = len(Xt); lam = 0.05; K = 3; B = 256
    with torch.no_grad(): nbr = shift_tolerant_knn(Xt, K)
    while True:
        frac = (time.time() - t0) / T
        if frac >= 1.0: break
        set_lr(opt, frac)
        idx = torch.randint(0, N, (B,), generator=gen)
        p_n = 0.4 * min(1.0, frac / 0.2)                 # ramp neighbour targets in over the first 20%
        use_n = torch.rand(B, generator=gen) < p_n
        idx_t = torch.where(use_n, nbr[idx, torch.randint(0, K, (B,), generator=gen)], idx)
        x = Xt[idx]
        zs = enc(clean_view(x))                          # clean self embedding
        zn = enc(clean_view(Xt[idx_t]))                  # clean target (self or neighbour)
        za = enc(make_view(x, gen)); zb = enc(make_view(x, gen))
        loss_pred = F.mse_loss(pred(za), zn) + F.mse_loss(pred(zb), zs)
        loss = (1 - lam) * loss_pred + lam * (sigreg(zs) + 0.5 * sigreg(za) + 0.5 * sigreg(zb)) / 2
        opt.zero_grad(); loss.backward(); opt.step()
    return make_encode(enc)
