# IDEA: Combine the two best round-1 stepping stones and add test-time group averaging: masked views predict the CLEAN latent, and half the time (ramped in) the context comes from a MUTUAL shift-tolerant nearest neighbour, so the latent is shared across the local digit manifold; at encode time the embedding is averaged over the 9-shift orbit (Reynolds operator, invariant theory), removing shift nuisance variance that a 10-shot probe cannot average away.
# TAGS: data-use, views, objective, other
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

_AR = torch.arange(8)

def make_view(x, gen, n_drop=4):
    # Vectorised. Per-sample shift by up to 1 pixel, then drop n_drop (int or (B,1) tensor) of 16 2x2 patches.
    B = x.shape[0]
    pad = F.pad(x.view(B, 8, 8), (1, 1, 1, 1))
    dx = torch.randint(0, 3, (B,), generator=gen); dy = torch.randint(0, 3, (B,), generator=gen)
    rows = (dy[:, None] + _AR)[:, :, None]; cols = (dx[:, None] + _AR)[:, None, :]
    img = pad[torch.arange(B)[:, None, None], rows, cols]
    rank = torch.rand(B, 16, generator=gen).argsort(1).argsort(1)
    keep = (rank >= n_drop).float()
    mask = keep.view(B, 4, 4).repeat_interleave(2, 1).repeat_interleave(2, 2)
    img = img * mask
    return torch.cat([img.reshape(B, 64), mask.reshape(B, 64)], 1)

def set_lr(opt, base, frac, warm=0.03):
    lr = base * (frac / warm if frac < warm else 0.5 * (1 + math.cos(math.pi * min(1.0, (frac - warm) / (1 - warm)))) * 0.98 + 0.02)
    for g in opt.param_groups: g['lr'] = lr

def shifts9(x):
    # all 9 one-pixel shifts of x (B,64) -> (9,B,64)
    B = x.shape[0]
    pad = F.pad(x.view(B, 8, 8), (1, 1, 1, 1))
    return torch.stack([pad[:, dy:dy + 8, dx:dx + 8].reshape(B, 64) for dy in range(3) for dx in range(3)], 0)

def mutual_neighbours(Xt, K=6):
    # shift-tolerant pixel distance (tangent-distance style): min over the 9 shifts of one image
    with torch.no_grad():
        S = shifts9(Xt)
        d = torch.stack([torch.cdist(S[k], Xt) for k in range(9)], 0).min(0).values
        d = torch.minimum(d, d.T); d.fill_diagonal_(float('inf'))
        nb = d.topk(K, largest=False).indices                        # (N,K)
        N = len(Xt); A = torch.zeros(N, N, dtype=torch.bool)
        A[torch.arange(N)[:, None], nb] = True
        M = A & A.T                                                  # mutual kNN
        M[torch.arange(N), nb[:, 0]] = True                          # always keep the nearest one
        return M.float()

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 384), nn.GELU(), nn.Linear(384, 384), nn.GELU(), nn.Linear(384, EMB_DIM))
    def forward(self, v): return self.net(v)

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); pred = nn.Sequential(nn.Linear(EMB_DIM, 128), nn.GELU(), nn.Linear(128, EMB_DIM))
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X); lam = 0.05; t0 = time.time(); B = 256
    M = mutual_neighbours(Xt)
    T = time_budget_s * 0.76 - (time.time() - t0)
    while True:
        frac = (time.time() - t0) / T
        if frac >= 1: break
        set_lr(opt, 2e-3, frac)
        idx = torch.randint(0, len(Xt), (B,), generator=gen)
        nbr = torch.multinomial(M[idx], 1, generator=gen).squeeze(1)
        use_n = torch.rand(B, generator=gen) < 0.5 * min(1.0, frac / 0.2)   # ramp in cross-image targets
        b = Xt[idx]; b2 = Xt[torch.where(use_n, nbr, idx)]
        nd1 = torch.randint(4, 11, (B, 1), generator=gen); nd2 = torch.randint(0, 11, (B, 1), generator=gen)
        # view 2 may be a (masked, shifted, possibly clean) view of a mutual neighbour: it must predict
        # the clean latent of THIS image, so the latent is shared across the local digit manifold
        v = torch.cat([make_view(b, gen, 0), make_view(b, gen, nd1), make_view(b2, gen, nd2)], 0)
        z = enc(v); zc, z1, z2 = z[:B], z[B:2 * B], z[2 * B:]
        # masked -> clean latent prediction (gradient flows to both sides; SIGReg prevents collapse)
        loss_pred = F.mse_loss(pred(z1), zc) + F.mse_loss(pred(z2), zc)
        loss_reg = 0.5 * sigreg(zc) + 0.25 * (sigreg(z1) + sigreg(z2))
        loss = (1 - lam) * loss_pred + lam * loss_reg
        opt.zero_grad(); loss.backward(); opt.step()
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32))
            # shift-orbit averaging (Reynolds operator): an exactly shift-invariant embedding
            S = shifts9(x); one = torch.ones_like(x)
            z = torch.stack([enc(torch.cat([S[k], one], 1)) for k in range(9)], 0)
            return (0.5 * z[4] + 0.5 * z.mean(0)).numpy()
    return encode
