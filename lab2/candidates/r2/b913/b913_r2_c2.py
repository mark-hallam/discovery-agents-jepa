# IDEA: Signal-processing view of the probe: the logistic probe is L2-regularised, so every one of SIGReg's 16 unit-variance dims gets equal prior weight even if it mostly encodes nuisance. Keep the mutual-latent-NN clean-target JEPA, then (a) average the learned encoder over the 9 one-pixel shifts (test-time ensembling of the nuisance group) and (b) scale each dim by its Wiener gain S/(S+N), measured from how well two corrupted views agree, so invariant dims dominate.
# TAGS: other, views, data-use, regularizer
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
    img = F.pad(x.view(B, 8, 8), (1, 1, 1, 1))
    dx = torch.randint(0, 3, (B,), generator=gen); dy = torch.randint(0, 3, (B,), generator=gen)
    ar = torch.arange(8)
    rows = (dy[:, None] + ar[None, :])[:, :, None].expand(B, 8, 8)
    cols = (dx[:, None] + ar[None, :])[:, None, :].expand(B, 8, 8)
    return img[torch.arange(B)[:, None, None], rows, cols].reshape(B, 64)

def patch_keep(B, n_drop, gen):
    # (B,16) 0/1 keep map with n_drop (int or (B,) tensor) patches dropped per sample (vectorised)
    rank = torch.rand(B, 16, generator=gen).argsort(1).argsort(1)
    if not torch.is_tensor(n_drop): n_drop = torch.full((B,), n_drop)
    return (rank >= n_drop[:, None]).float()

def up(keep):
    B = keep.shape[0]
    return keep.view(B, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3).reshape(B, 64)

def full(x): return torch.cat([x, torch.ones_like(x)], 1)

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
    def forward(self, v): return self.net(v)

def set_lr(opt, base, frac):
    lr = base * (0.5 * (1 + math.cos(math.pi * min(1.0, frac))) * 0.98 + 0.02)
    for g in opt.param_groups: g['lr'] = lr

def all_shifts(x):
    # (B,64) -> (9,B,64): the clean image and its 8 one-pixel shifts (zero padded)
    B = x.shape[0]; img = F.pad(x.view(B, 8, 8), (1, 1, 1, 1))
    return torch.stack([img[:, dy:dy + 8, dx:dx + 8].reshape(B, 64) for dy in range(3) for dx in range(3)])

def tta(enc, x):
    xs = all_shifts(x); S, B, _ = xs.shape
    z = enc(full(xs.reshape(S * B, 64))).view(S, B, -1)
    return 0.5 * enc(full(x)) + 0.5 * z.mean(0)

def wiener_gain(enc, Xt, gen, reps=2):
    # per-dim S/(S+N): S = covariance between two independently corrupted views, N = half var of their difference
    with torch.no_grad():
        S = 0.; N = 0.; B = len(Xt)
        for _ in range(reps):
            ma = up(patch_keep(B, 4, gen)); mb = up(patch_keep(B, 4, gen))
            za = enc(torch.cat([shift(Xt, gen) * ma, ma], 1)); zb = enc(torch.cat([shift(Xt, gen) * mb, mb], 1))
            za = za - za.mean(0); zb = zb - zb.mean(0)
            S = S + (za * zb).mean(0) / reps; N = N + 0.5 * ((za - zb) ** 2).mean(0) / reps
        S = S.clamp(min=0)
        g = S / (S + N + 1e-8)
        return g.clamp(min=0.05) / g.max().clamp(min=1e-6)

def make_encode(enc, Xt, gen):
    enc.eval()
    g = wiener_gain(enc, Xt, gen)
    with torch.no_grad(): mu = tta(enc, Xt).mean(0)
    def encode(Xnp):
        with torch.no_grad():
            z = tta(enc, torch.from_numpy(Xnp.astype(np.float32)))
            return ((z - mu) * g).numpy()
    return encode

def knn_graph(enc, Xt, k=4):
    # mutual k-NN in the current latent space; falls back to self where no mutual neighbour exists
    with torch.no_grad():
        z = enc(full(Xt)); z = (z - z.mean(0)) / (z.std(0) + 1e-6)
        d = torch.cdist(z, z); d.fill_diagonal_(float('inf'))
        nn_idx = d.topk(k, largest=False).indices                 # (N,k)
        N = len(Xt); adj = torch.zeros(N, N, dtype=torch.bool)
        adj[torch.arange(N)[:, None], nn_idx] = True
        mutual = adj & adj.t()
        ok = mutual[torch.arange(N)[:, None], nn_idx]             # (N,k)
        self_idx = torch.arange(N)[:, None].expand(N, k)
        return torch.where(ok, nn_idx, self_idx)

def train(X, seed, time_budget_s):
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); pred = nn.Sequential(nn.Linear(EMB_DIM, 64), nn.GELU(), nn.Linear(64, EMB_DIM))
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=2e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X); lam = 0.05; t0 = time.time(); T = time_budget_s * 0.78; B = 256; k = 4
    graph = None; last_refresh = -1.0; warm = 0.3
    while True:
        el = time.time() - t0
        if el >= T: break
        frac = el / T; set_lr(opt, 2e-3, frac)
        if frac > warm and (graph is None or frac - last_refresh > 0.07):
            graph = knn_graph(enc, Xt, k); last_refresh = frac
        idx = torch.randint(0, len(Xt), (B,), generator=gen)
        b = Xt[idx]
        if graph is None: tgt = b
        else:
            pick = graph[idx, torch.randint(0, k, (B,), generator=gen)]
            use = torch.rand(B, generator=gen) < 0.6
            tgt = Xt[torch.where(use, pick, idx)]
        zt = enc(full(tgt))                                        # clean embedding of image or its neighbour
        ma = up(patch_keep(B, 4, gen)); mb = up(patch_keep(B, 4, gen))
        za = enc(torch.cat([shift(b, gen) * ma, ma], 1)); zb = enc(torch.cat([shift(b, gen) * mb, mb], 1))
        loss_pred = (F.mse_loss(pred(za), zt) + F.mse_loss(pred(zb), zt)) / 2
        loss = (1 - lam) * loss_pred + lam * (sigreg(za) + sigreg(zb) + sigreg(zt)) / 3
        opt.zero_grad(); loss.backward(); opt.step()
    return make_encode(enc, Xt, gen)
