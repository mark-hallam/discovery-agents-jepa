# IDEA: Diffusion-map JEPA. Masked views predict the CLEAN embedding of the same image (best r1 idea), and in addition the clean embedding of image i must predict the clean embedding of an image reached by a 1-2 step random walk on a shift-tolerant mutual-ish kNN graph; with SIGReg this makes the encoder learn graph-Laplacian eigenfunctions, the features label propagation uses for few-shot. Final weights are an EMA (SWA-style) average.
# TAGS: views, objective, data-use, target-encoder, optimisation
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
    # per-sample random shift by up to 1 pixel; returns images and the shift index (0..8)
    B = x.shape[0]
    img = F.pad(x.view(B, 1, 8, 8), (1, 1, 1, 1))
    s = torch.randint(0, 9, (B,), generator=gen)
    out = torch.empty(B, 1, 8, 8)
    for k in range(9):
        m = s == k
        if m.any():
            dy, dx = k // 3, k % 3
            out[m] = img[m][:, :, dy:dy + 8, dx:dx + 8]
    return out, s

def make_view(x, gen, lo=4, hi=4):
    # shift, then drop between lo and hi (inclusive) of the 16 2x2 patches, per sample
    B = x.shape[0]
    img, s = shift(x, gen)
    rank = torch.rand(B, 16, generator=gen).argsort(1).argsort(1)
    k = torch.randint(lo, hi + 1, (B, 1), generator=gen)
    keep = (rank >= k).float()
    mask = keep.view(B, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3)
    img = img * mask
    return torch.cat([img.reshape(B, 64), mask.reshape(B, 64)], 1), keep, s

def clean_view(x):
    return torch.cat([x, torch.ones_like(x)], 1)

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
    def forward(self, v): return self.net(v)

def set_lr(opt, frac, base=1e-3):
    # cosine schedule driven by the fraction of the time budget used
    lr = base * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(frac, 1.0))))
    for g in opt.param_groups: g['lr'] = lr

def make_encode(enc):
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32))
            return enc(clean_view(x)).numpy()
    return encode

def knn_graph(Xt, k=5):
    # shift-tolerant distance: min over the 9 one-pixel shifts of the second image
    N = Xt.shape[0]
    img = F.pad(Xt.view(N, 1, 8, 8), (1, 1, 1, 1))
    best = torch.full((N, N), 1e9)
    for q in range(9):
        dy, dx = q // 3, q % 3
        S = img[:, :, dy:dy + 8, dx:dx + 8].reshape(N, 64)
        best = torch.minimum(best, torch.cdist(Xt, S))
    best = torch.minimum(best, best.t())
    best.fill_diagonal_(1e9)
    return best.topk(k, largest=False).indices        # (N, k)

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    t0 = time.time()
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); ema = Encoder(); ema.load_state_dict(enc.state_dict())
    pred = nn.Sequential(nn.Linear(EMB_DIM, 64), nn.GELU(), nn.Linear(64, EMB_DIM))
    pred_n = nn.Sequential(nn.Linear(EMB_DIM, 64), nn.GELU(), nn.Linear(64, EMB_DIM))
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()) + list(pred_n.parameters()), lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X); N = len(Xt); lam = 0.05; T = time_budget_s * 0.75
    nbr = knn_graph(Xt, 5); B = 192
    while True:
        el = time.time() - t0
        if el >= T: break
        frac = el / T; set_lr(opt, frac)
        idx = torch.randint(0, N, (B,), generator=gen)
        # random walk on the kNN graph: 1 step, or 2 steps half of the time
        j = nbr[idx, torch.randint(0, nbr.shape[1], (B,), generator=gen)]
        j2 = nbr[j, torch.randint(0, nbr.shape[1], (B,), generator=gen)]
        two = torch.rand(B, generator=gen) < 0.5
        j = torch.where(two, j2, j)
        b = Xt[idx]
        z = enc(torch.cat([clean_view(b), clean_view(Xt[j]), make_view(b, gen, 3, 9)[0], make_view(b, gen, 3, 9)[0]], 0))
        zt, zn, za, zb = z[:B], z[B:2 * B], z[2 * B:3 * B], z[3 * B:]
        loss_self = F.mse_loss(pred(za), zt) + F.mse_loss(pred(zb), zt)
        w_n = min(1.0, frac / 0.15)                    # ramp in the cross-image term
        loss_nbr = F.mse_loss(pred_n(zt), zn) + F.mse_loss(pred_n(zn), zt) + 0.5 * F.mse_loss(pred_n(za), zn)
        reg = (sigreg(torch.cat([zt, zn], 0)) + 0.5 * sigreg(za) + 0.5 * sigreg(zb)) / 2
        loss = (1 - lam) * (loss_self + w_n * loss_nbr) + lam * reg
        opt.zero_grad(); loss.backward(); opt.step()
        d = 0.0 if frac < 0.5 else 0.99                # weight averaging over the second half
        with torch.no_grad():
            for pe, p in zip(ema.parameters(), enc.parameters()): pe.mul_(d).add_(p, alpha=1 - d)
    return make_encode(ema)
