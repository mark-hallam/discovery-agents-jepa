# IDEA: Questions the assumption that the encoder should see raw pixels through a permutation-blind MLP: borrow classic vision tooling (fixed Sobel edge filters as in HOG, plus a weight-shared conv encoder) so the JEPA learns from oriented-stroke maps with a built-in 1-pixel-shift prior; trained with the mutual-latent-NN clean-target JEPA. Filters are fixed, not fitted to X; all mapping to 16-d is learned.
# TAGS: architecture, views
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

SOBEL = torch.tensor([[[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]],
                      [[-1., -2., -1.], [0., 0., 0.], [1., 2., 1.]]]).unsqueeze(1) / 4.0   # (2,1,3,3), fixed

class Encoder(nn.Module):
    # input v = [pixels(64), mask(64)] -> channels [pixel, mask, d/dx, d/dy, |grad|] on the 8x8 grid
    def __init__(self):
        super().__init__()
        self.register_buffer('sobel', SOBEL.clone())
        self.conv = nn.Sequential(nn.Conv2d(5, 16, 3, padding=1), nn.GELU(),
                                  nn.Conv2d(16, 32, 3, padding=1, stride=2), nn.GELU())   # -> (32,4,4)
        self.head = nn.Sequential(nn.Linear(32 * 16 + 64, 192), nn.GELU(), nn.Linear(192, EMB_DIM))
    def forward(self, v):
        B = v.shape[0]
        px = v[:, :64].view(B, 1, 8, 8); m = v[:, 64:].view(B, 1, 8, 8)
        g = F.conv2d(px, self.sobel, padding=1) * m            # edges only where pixels are visible
        mag = g.pow(2).sum(1, keepdim=True).add(1e-6).sqrt()
        h = self.conv(torch.cat([px, m, g, mag], 1)).reshape(B, -1)
        return self.head(torch.cat([h, v[:, :64]], 1))

def set_lr(opt, base, frac):
    lr = base * (0.5 * (1 + math.cos(math.pi * min(1.0, frac))) * 0.98 + 0.02)
    for g in opt.param_groups: g['lr'] = lr

def make_encode(enc):
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            return enc(full(torch.from_numpy(Xnp.astype(np.float32)))).numpy()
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
    Xt = torch.from_numpy(X); lam = 0.05; t0 = time.time(); T = time_budget_s * 0.82; B = 256; k = 4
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
    return make_encode(enc)
