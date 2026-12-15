# IDEA: Kin prediction with false-kin filtering (co-training agreement + co-teaching small-loss trimming from noisy-label learning). A neighbour becomes a prediction target only if two independent similarity judges agree (mutual kNN in the learned latent AND in shift-tolerant pixel kNN), and within each batch the 25% highest-loss neighbour pairs are dropped, so selection favours true same-digit pairs that a 10-shot probe needs.
# TAGS: data-use, views, objective
import time, math, numpy as np, torch, torch.nn as nn, torch.nn.functional as F

EMB_DIM = 16

def sigreg(z, n_dirs=32, n_t=17):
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

_R = torch.arange(8).view(8, 1).expand(8, 8).reshape(1, 64)
_C = torch.arange(8).view(1, 8).expand(8, 8).reshape(1, 64)

def shift(x, gen):
    # per-sample random shift by up to 1 pixel (zero padded). x: (B,64)
    B = x.shape[0]
    p = F.pad(x.view(B, 1, 8, 8), (1, 1, 1, 1)).reshape(B, 100)
    d = torch.randint(0, 3, (B, 2), generator=gen)
    return p.gather(1, (d[:, :1] + _R) * 10 + d[:, 1:] + _C)

def patch_mask(B, n_drop, gen):
    # (B,64) mask with n_drop (int or (lo,hi)) of the 16 2x2 patches zeroed
    rank = torch.rand(B, 16, generator=gen).argsort(1).argsort(1)
    if isinstance(n_drop, tuple):
        n_drop = torch.randint(n_drop[0], n_drop[1] + 1, (B, 1), generator=gen)
    keep = (rank >= n_drop).float()
    return keep.view(B, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3).reshape(B, 64)

def view(img, mask):
    return torch.cat([img * mask, mask], 1)

def set_lr(opt, base, frac):
    lr = base * min(1.0, frac / 0.03 + 0.02) * (0.5 * (1 + math.cos(math.pi * min(frac, 1.0))) * 0.98 + 0.02)
    for g in opt.param_groups: g['lr'] = lr

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
    def forward(self, v): return self.net(v)

def clean(x):
    return torch.cat([x, torch.ones_like(x)], 1)

def make_encode(enc):
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32))
            return enc(clean(x)).numpy()
    return encode

def pixel_knn_mask(Xt, k):
    # (N,N) bool: j among the k nearest of i under min-over-9-shifts pixel distance (only used to choose targets)
    N = len(Xt)
    P = F.pad(Xt.view(N, 8, 8), (1, 1, 1, 1))
    d = None
    for dy in range(3):
        for dx in range(3):
            S = P[:, dy:dy + 8, dx:dx + 8].reshape(N, 64)
            dd = (Xt * Xt).sum(1, keepdim=True) + (S * S).sum(1)[None] - 2 * Xt @ S.T
            d = dd if d is None else torch.minimum(d, dd)
    d.fill_diagonal_(float('inf'))
    idx = d.topk(k, 1, largest=False).indices
    M = torch.zeros(N, N, dtype=torch.bool); M.scatter_(1, idx, True)
    return M | M.T

def latent_mutual(enc, Xt, k):
    with torch.no_grad():
        z = enc(clean(Xt)); z = F.normalize(z - z.mean(0), dim=1)
        s = z @ z.T; s.fill_diagonal_(-2)
        idx = s.topk(k, 1).indices
    N = len(Xt); M = torch.zeros(N, N, dtype=torch.bool); M.scatter_(1, idx, True)
    return M & M.T

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    t0 = time.time()
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); pred = nn.Sequential(nn.Linear(EMB_DIM, 64), nn.GELU(), nn.Linear(64, EMB_DIM))
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X); N = len(Xt); lam = 0.05; T = time_budget_s * 0.82; B = 256
    PIX = pixel_knn_mask(Xt, 20)
    A = None; next_mine = 0.25; ones = torch.ones(B, 64); ar = torch.arange(B)
    while True:
        frac = (time.time() - t0) / T
        if frac >= 1: break
        set_lr(opt, 1e-3, frac)
        if frac >= next_mine:                         # self-pair warm-up, then re-mine agreed kin 10x
            A = latent_mutual(enc, Xt, 10) & PIX; next_mine += 0.075
        i = torch.randint(0, N, (B,), generator=gen); j = i
        is_nb = torch.zeros(B, dtype=torch.bool)
        if A is not None:
            Ai = A[i]
            r = torch.rand(B, N, generator=gen) * Ai
            cand = r.argmax(1)
            is_nb = Ai.any(1) & (torch.rand(B, generator=gen) < 0.6)
            j = torch.where(is_nb, cand, i)
        va = view(shift(Xt[i], gen), patch_mask(B, 4, gen))
        vb = view(shift(Xt[j], gen), patch_mask(B, 4, gen))
        vc = view(Xt[i], ones)
        z = enc(torch.cat([va, vb, vc])); za, zb, zc = z[:B], z[B:2 * B], z[2 * B:]
        per = ((pred(za) - zb) ** 2).mean(1) + ((pred(zb) - za) ** 2).mean(1)
        w = torch.ones(B)
        if is_nb.sum() > 8:                           # co-teaching: drop the worst 25% of kin pairs
            pl = per.detach().clone(); pl[~is_nb] = -1
            n_drop = int(0.25 * is_nb.sum().item())
            w[pl.topk(n_drop).indices] = 0
        loss_pred = (per * w).sum() / w.sum() + 0.5 * F.mse_loss(pred(zb), zc)
        loss = (1 - lam) * loss_pred + lam * (sigreg(za) + sigreg(zb) + sigreg(zc)) / 3
        opt.zero_grad(); loss.backward(); opt.step()
    return make_encode(enc)
