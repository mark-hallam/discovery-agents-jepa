# IDEA: Question the assumption that one-pixel shifts plus patch dropping are the right nuisances for a clean-target JEPA: one context view uses Simard-style elastic distortion (smooth random displacement field plus small affine warp, the augmentation that made MLPs strong on handwritten digits) and predicts the CLEAN embedding, so the code must absorb handwriting-style variation; latent mutual-kNN neighbour targets after warm-up.
# TAGS: views, masking, data-use, objective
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
    # (9, B, 64): every shift by up to one pixel (zero padded)
    B = x.shape[0]
    img = F.pad(x.view(B, 8, 8), (1, 1, 1, 1))
    return torch.stack([img[:, dy:dy + 8, dx:dx + 8].reshape(B, 64) for dy in range(3) for dx in range(3)], 0)

def shift(x, gen):
    S = all_shifts(x); idx = torch.randint(0, 9, (x.shape[0],), generator=gen)
    return S[idx, torch.arange(x.shape[0])]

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
    N = d.shape[0]; d = d.clone(); d.fill_diagonal_(float('inf'))
    nn_idx = d.topk(k, largest=False).indices
    adj = torch.zeros(N, N, dtype=torch.bool); adj[torch.arange(N)[:, None], nn_idx] = True
    return nn_idx, adj & adj.t()

def pixel_graph(Xt, k):
    # shift-invariant distance: min over the 9 one-pixel shifts of image i against image j
    with torch.no_grad():
        S = all_shifts(Xt)
        d = torch.stack([torch.cdist(S[s], Xt) for s in range(9)], 0).min(0).values
        d = torch.minimum(d, d.t())
        nn_idx, mutual = mutual_from_dist(d, k)
    return nn_idx, mutual

def latent_graph(enc, Xt, k, pix_mutual):
    with torch.no_grad():
        z = enc(full(Xt)); z = (z - z.mean(0)) / (z.std(0) + 1e-6)
        nn_idx, mutual = mutual_from_dist(torch.cdist(z, z), k)
    return nn_idx, mutual | (pix_mutual & mutual.any(1, keepdim=True).logical_not())

def to_table(nn_idx, mutual):
    N, k = nn_idx.shape
    ok = mutual[torch.arange(N)[:, None], nn_idx]
    return torch.where(ok, nn_idx, torch.arange(N)[:, None].expand(N, k))

def elastic(x, gen, alpha=0.9, rot=0.26, scl=0.1, shear=0.15, trans=0.25):
    # Simard-style views: random affine (rotation, scale, shear, translation) plus a smooth random
    # displacement field (coarse 3x3 noise upsampled), applied with bilinear resampling
    B = x.shape[0]
    r = lambda: torch.rand(B, generator=gen) * 2 - 1
    th, s, sh = r() * rot, 1 + r() * scl, r() * shear
    c, si = torch.cos(th), torch.sin(th)
    A = torch.zeros(B, 2, 3)
    A[:, 0, 0] = s * c; A[:, 0, 1] = s * (-si + sh); A[:, 1, 0] = s * si; A[:, 1, 1] = s * c
    A[:, 0, 2] = r() * trans; A[:, 1, 2] = r() * trans
    grid = F.affine_grid(A, (B, 1, 8, 8), align_corners=False)
    disp = torch.randn(B, 2, 3, 3, generator=gen) * (alpha / 8)
    disp = F.interpolate(disp, size=(8, 8), mode='bicubic', align_corners=True).permute(0, 2, 3, 1)
    out = F.grid_sample(x.view(B, 1, 8, 8), grid + disp, mode='bilinear', padding_mode='zeros', align_corners=False)
    return out.reshape(B, 64).clamp(0, 1)

def latent_graph_c(enc, Xt, k):
    with torch.no_grad():
        z = enc(full(Xt)); z = (z - z.mean(0)) / (z.std(0) + 1e-6)
        return to_table(*mutual_from_dist(torch.cdist(z, z), k))

def train(X, seed, time_budget_s):
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); pred = nn.Sequential(nn.Linear(EMB_DIM, 64), nn.GELU(), nn.Linear(64, EMB_DIM))
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=2e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X); lam = 0.05; t0 = time.time(); T = time_budget_s * 0.8; B = 256; k = 4
    graph = None; last_refresh = -1.0; warm = 0.3
    while True:
        el = time.time() - t0
        if el >= T: break
        frac = el / T; set_lr(opt, 2e-3, frac)
        if frac > warm and (graph is None or frac - last_refresh > 0.08):
            graph = latent_graph_c(enc, Xt, k); last_refresh = frac
        idx = torch.randint(0, len(Xt), (B,), generator=gen)
        b = Xt[idx]
        if graph is None: tgt = b
        else:
            pick = graph[idx, torch.randint(0, k, (B,), generator=gen)]
            use = torch.rand(B, generator=gen) < 0.6
            tgt = Xt[torch.where(use, pick, idx)]
        zt = enc(full(tgt))                                        # clean embedding of image or neighbour
        nd = torch.randint(2, 6, (B,), generator=gen)
        ma = up(patch_keep(B, nd, gen)); mb = up(patch_keep(B, 4, gen))
        za = enc(torch.cat([elastic(b, gen) * ma, ma], 1)); zb = enc(torch.cat([shift(b, gen) * mb, mb], 1))
        loss_pred = (F.mse_loss(pred(za), zt) + F.mse_loss(pred(zb), zt)) / 2
        loss = (1 - lam) * loss_pred + lam * (sigreg(za) + sigreg(zb) + sigreg(zt)) / 3
        opt.zero_grad(); loss.backward(); opt.step()
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            return enc(full(torch.from_numpy(Xnp.astype(np.float32)))).numpy()
    return encode
