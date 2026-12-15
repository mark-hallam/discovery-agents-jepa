# IDEA: Graph signal processing instead of a random neighbour: the JEPA target is a heat-kernel low-pass filtered clean embedding, (1-a)*z_i + a*sum_j W_ij z_j over a self-tuning Gaussian kNN graph in latent space (spectral-clustering kernel, neighbours read from a detached memory bank kept fresh every step), with a ramped after warm-up; this smooths the code along the data manifold so clusters tighten for the 10-shot probe, with lower target noise than single-neighbour swaps.
# TAGS: objective, target-encoder, data-use, regularizer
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
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
    def forward(self, v): return self.net(v)

def diffusion_graph(bank, k=8):
    # self-tuning Gaussian kernel (Zelnik-Manor & Perona): sigma_i = distance to 7th neighbour
    z = (bank - bank.mean(0)) / (bank.std(0) + 1e-6)
    d = torch.cdist(z, z); d.fill_diagonal_(float('inf'))
    dk, ik = d.topk(k, largest=False)                          # (N,k)
    sig = dk[:, -1].clamp_min(1e-6)
    w = torch.exp(-dk ** 2 / (sig[:, None] * sig[ik]))
    return ik, w / w.sum(1, keepdim=True)

def train(X, seed, time_budget_s):
    t0 = time.time()
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); pred = nn.Sequential(nn.Linear(EMB_DIM, 64), nn.GELU(), nn.Linear(64, EMB_DIM))
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=2e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X); lam = 0.05; T = time_budget_s * 0.8; B = 256; k = 8
    warm = 0.25; last_refresh = -1.0; graph = None
    with torch.no_grad(): bank = enc(full(Xt))
    while True:
        el = time.time() - t0
        if el >= T: break
        frac = el / T; set_lr(opt, 2e-3, frac)
        if frac > warm and (graph is None or frac - last_refresh > 0.08):
            with torch.no_grad(): bank = enc(full(Xt))
            graph = diffusion_graph(bank, k); last_refresh = frac
        idx = torch.randint(0, len(Xt), (B,), generator=gen)
        b = Xt[idx]
        zc = enc(full(b))                                          # clean embedding (what the probe sees)
        with torch.no_grad(): bank[idx] = zc.detach()
        if graph is None: zt = zc
        else:
            a = 0.6 * min(1.0, (frac - warm) / 0.25)
            ik, w = graph[0][idx], graph[1][idx]
            zt = (1 - a) * zc + a * (w.unsqueeze(-1) * bank[ik]).sum(1)
        ma = up(patch_keep(B, 4, gen)); mb = up(patch_keep(B, 4, gen))
        za = enc(torch.cat([shift(b, gen) * ma, ma], 1)); zb = enc(torch.cat([shift(b, gen) * mb, mb], 1))
        loss_pred = (F.mse_loss(pred(za), zt) + F.mse_loss(pred(zb), zt)) / 2
        loss = (1 - lam) * loss_pred + lam * (sigreg(za) + sigreg(zb) + 2 * sigreg(zc)) / 4
        opt.zero_grad(); loss.backward(); opt.step()
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            return enc(full(torch.from_numpy(Xnp.astype(np.float32)))).numpy()
    return encode
