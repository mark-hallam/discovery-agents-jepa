# IDEA: Neighbour-target JEPA whose graph comes from the input space, not the half-trained encoder: a shift-tolerant (tangent-distance style, from classic pattern recognition) mutual k-NN graph on raw pixels is built once at t=0, so from the first step masked/shifted views predict the CLEAN embedding of either the image itself or a high-purity neighbour, with no warm-up and no early-graph noise; the latent graph is blended in only late.
# TAGS: views, data-use, objective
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
    # (9, B, 64): every shift by up to 1 pixel
    B = x.shape[0]
    img = F.pad(x.view(B, 8, 8), (1, 1, 1, 1))
    return torch.stack([img[:, dy:dy + 8, dx:dx + 8].reshape(B, 64) for dy in range(3) for dx in range(3)], 0)

def shift(x, gen):
    B = x.shape[0]
    return all_shifts(x)[torch.randint(0, 9, (B,), generator=gen), torch.arange(B)]

def patch_keep(B, n_drop, gen):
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

def mutual_from_dist(d, k):
    # mutual k-NN; where none is mutual, fall back to the single nearest neighbour
    N = d.shape[0]; d = d.clone(); d.fill_diagonal_(float('inf'))
    nn_idx = d.topk(k, largest=False).indices
    adj = torch.zeros(N, N, dtype=torch.bool); adj[torch.arange(N)[:, None], nn_idx] = True
    ok = (adj & adj.t())[torch.arange(N)[:, None], nn_idx]
    ok[:, 0] = True                                                  # nearest neighbour always kept
    return torch.where(ok, nn_idx, nn_idx[:, :1].expand(N, k))

def pixel_graph(Xt, k):
    # shift-tolerant distance: min over the 9 one-pixel shifts of the query (cheap tangent distance)
    S = all_shifts(Xt)
    d = torch.stack([torch.cdist(S[s], Xt) for s in range(9)], 0).min(0).values
    d = torch.minimum(d, d.t())
    return mutual_from_dist(d, k)

def latent_graph(enc, Xt, k):
    with torch.no_grad():
        z = enc(full(Xt)); z = (z - z.mean(0)) / (z.std(0) + 1e-6)
        return mutual_from_dist(torch.cdist(z, z), k)

def train(X, seed, time_budget_s):
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); pred = nn.Sequential(nn.Linear(EMB_DIM, 64), nn.GELU(), nn.Linear(64, EMB_DIM))
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=2e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X); lam = 0.05; t0 = time.time(); T = time_budget_s * 0.8; B = 256; k = 5
    pg = pixel_graph(Xt, k); graph = pg; last_refresh = -1.0
    while True:
        el = time.time() - t0
        if el >= T: break
        frac = el / T; set_lr(opt, 2e-3, frac)
        if frac > 0.6 and frac - last_refresh > 0.1:             # late: half pixel graph, half latent graph
            lg = latent_graph(enc, Xt, k); last_refresh = frac
            graph = torch.cat([pg, lg], 1)
        idx = torch.randint(0, len(Xt), (B,), generator=gen)
        b = Xt[idx]
        pick = graph[idx, torch.randint(0, graph.shape[1], (B,), generator=gen)]
        use = torch.rand(B, generator=gen) < 0.6
        zt = enc(full(Xt[torch.where(use, pick, idx)]))           # clean embedding of image or its neighbour
        ma = up(patch_keep(B, 4, gen)); mb = up(patch_keep(B, 4, gen))
        za = enc(torch.cat([shift(b, gen) * ma, ma], 1)); zb = enc(torch.cat([shift(b, gen) * mb, mb], 1))
        loss_pred = (F.mse_loss(pred(za), zt) + F.mse_loss(pred(zb), zt)) / 2
        loss = (1 - lam) * loss_pred + lam * (sigreg(za) + sigreg(zb) + sigreg(zt)) / 3
        opt.zero_grad(); loss.backward(); opt.step()
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            return enc(full(torch.from_numpy(Xnp.astype(np.float32)))).numpy()
    return encode
