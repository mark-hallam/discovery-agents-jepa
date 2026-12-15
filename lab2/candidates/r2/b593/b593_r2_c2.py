# IDEA: PCA-16 wins because the digit manifold is close to linear, so stop assuming the code must come out of a purely deep net: the encoder is a learned linear map plus a nonlinear residual MLP (wide-and-deep / ResNet idea), and an interpolation-consistency JEPA term (from semi-supervised learning) makes a predictor map the mixed latents of two images to the clean embedding of their pixel mixup, on top of the clean-target + mutual-kNN objective; this pushes a linearly separable, PCA-like-but-learned code.
# TAGS: architecture, objective, predictor, data-use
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

def all_shifts(x):
    # (9, B, 64): the full orbit of x under the 3x3 one-pixel shift set
    B = x.shape[0]
    img = F.pad(x.view(B, 8, 8), (1, 1, 1, 1))
    return torch.stack([img[:, dy:dy + 8, dx:dx + 8].reshape(B, 64) for dy in range(3) for dx in range(3)], 0)

def patch_keep(B, n_drop, gen):
    rank = torch.rand(B, 16, generator=gen).argsort(1).argsort(1)
    if not torch.is_tensor(n_drop): n_drop = torch.full((B,), n_drop)
    return (rank >= n_drop[:, None]).float()

def up(keep):
    B = keep.shape[0]
    return keep.view(B, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3).reshape(B, 64)

def full(x): return torch.cat([x, torch.ones_like(x)], 1)

def set_lr(opt, base, frac):
    lr = base * (0.5 * (1 + math.cos(math.pi * min(1.0, frac))) * 0.98 + 0.02)
    for g in opt.param_groups: g['lr'] = lr

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = nn.Linear(64, EMB_DIM)                       # learned linear path on the (masked) image
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
        self.gate = nn.Parameter(torch.tensor(0.3))              # starts linear-dominated, learns how much residual to use
    def forward(self, v): return self.lin(v[:, :64]) + self.gate * self.net(v)

def knn_graph(enc, Xt, k=4):
    with torch.no_grad():
        z = enc(full(Xt)); z = (z - z.mean(0)) / (z.std(0) + 1e-6)
        d = torch.cdist(z, z); d.fill_diagonal_(float('inf'))
        nn_idx = d.topk(k, largest=False).indices
        N = len(Xt); adj = torch.zeros(N, N, dtype=torch.bool)
        adj[torch.arange(N)[:, None], nn_idx] = True
        mutual = adj & adj.t()
        ok = mutual[torch.arange(N)[:, None], nn_idx]
        self_idx = torch.arange(N)[:, None].expand(N, k)
        return torch.where(ok, nn_idx, self_idx)

def train(X, seed, time_budget_s):
    t0 = time.time()
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); pred = nn.Sequential(nn.Linear(EMB_DIM, 64), nn.GELU(), nn.Linear(64, EMB_DIM))
    mixpred = nn.Sequential(nn.Linear(EMB_DIM + 1, 64), nn.GELU(), nn.Linear(64, EMB_DIM))
    params = list(enc.parameters()) + list(pred.parameters()) + list(mixpred.parameters())
    opt = torch.optim.AdamW(params, lr=2e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X); lam = 0.05; T = time_budget_s * 0.8; B = 256; k = 4; mu = 0.3
    graph = None; last_refresh = -1.0; warm = 0.3
    while True:
        el = time.time() - t0
        if el >= T: break
        frac = el / T; set_lr(opt, 2e-3, frac)
        if frac > warm and (graph is None or frac - last_refresh > 0.08):
            graph = knn_graph(enc, Xt, k); last_refresh = frac
        idx = torch.randint(0, len(Xt), (B,), generator=gen)
        b = Xt[idx]
        if graph is None: tgt = b
        else:
            pick = graph[idx, torch.randint(0, k, (B,), generator=gen)]
            use = torch.rand(B, generator=gen) < 0.6
            tgt = Xt[torch.where(use, pick, idx)]
        zt = enc(full(tgt))
        ma = up(patch_keep(B, 4, gen)); mb = up(patch_keep(B, 4, gen))
        za = enc(torch.cat([shift(b, gen) * ma, ma], 1)); zb = enc(torch.cat([shift(b, gen) * mb, mb], 1))
        loss_pred = (F.mse_loss(pred(za), zt) + F.mse_loss(pred(zb), zt)) / 2
        # interpolation consistency: predict clean latent of a pixel mixup from the mixed latents of its parts
        perm = torch.randperm(B, generator=gen)
        l = 0.2 + 0.6 * torch.rand(B, 1, generator=gen)
        zc = enc(full(b))
        zmix_in = l * zc + (1 - l) * zc[perm]
        zmix_t = enc(full(l * b + (1 - l) * b[perm]))
        loss_mix = F.mse_loss(mixpred(torch.cat([zmix_in, l], 1)), zmix_t)
        loss = (1 - lam) * (loss_pred + mu * loss_mix) + lam * (sigreg(za) + sigreg(zb) + 2 * sigreg(zt)) / 4
        opt.zero_grad(); loss.backward(); opt.step()
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            return enc(full(torch.from_numpy(Xnp.astype(np.float32)))).numpy()
    return encode
