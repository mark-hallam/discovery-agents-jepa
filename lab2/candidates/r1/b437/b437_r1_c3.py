# IDEA: Drop the assumption that the two views must come from the same image. After a warm-up, the target is the clean latent of a random member of {image, its 3 nearest neighbours in the current learned latent space} (neighbours refreshed periodically), predicted from a masked, shifted view. Borrowed from diffusion maps: one step of the neighbour random walk makes the low-conditional-variance features the slow modes of the data manifold (cluster identity), which is what a 10-shot probe needs.
# TAGS: data-use, views, target-encoder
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

def make_view(x, gen, n_drop=4, shift=True):
    # x: (B, 64). Per-sample shift by up to 1 pixel, then drop n_drop (int or (lo,hi)) of 16 2x2 patches.
    # Vectorised (no per-sample python loop) so far more steps fit in the budget.
    B = x.shape[0]
    img = F.pad(x.view(B, 8, 8), (1, 1, 1, 1))
    if shift:
        dy = torch.randint(0, 3, (B,), generator=gen); dx = torch.randint(0, 3, (B,), generator=gen)
    else:
        dy = torch.ones(B, dtype=torch.long); dx = torch.ones(B, dtype=torch.long)
    rows = (dy[:, None] + _AR)[:, :, None]; cols = (dx[:, None] + _AR)[:, None, :]
    img = img[torch.arange(B)[:, None, None], rows, cols]
    rank = torch.rand(B, 16, generator=gen).argsort(1).argsort(1)
    if isinstance(n_drop, tuple):
        nd = torch.randint(n_drop[0], n_drop[1] + 1, (B, 1), generator=gen)
    else:
        nd = n_drop
    keep = (rank >= nd).float()
    mask = keep.view(B, 4, 4).repeat_interleave(2, 1).repeat_interleave(2, 2)
    img = img * mask
    return torch.cat([img.reshape(B, 64), mask.reshape(B, 64)], 1)

def clean_view(x):
    return torch.cat([x, torch.ones_like(x)], 1)

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
    def forward(self, v): return self.net(v)

def set_lr(opt, frac, base=1e-3):
    # cosine decay driven by elapsed-time fraction, so it adapts to whatever step rate the machine gives
    lr = base * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(frac, 1.0))))
    for g in opt.param_groups: g['lr'] = lr

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    t0 = time.time()  # clock starts before lazy torch/optimizer init, which can cost seconds
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); pred = nn.Sequential(nn.Linear(EMB_DIM, 64), nn.GELU(), nn.Linear(64, EMB_DIM))
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X); N = len(Xt); lam = 0.05; T = time_budget_s * 0.85
    K = 3; WARM = 0.25; REFRESH = 0.05
    nbr = torch.arange(N)[:, None].repeat(1, K + 1)      # column 0 = self; warm-up: all self
    next_refresh = WARM
    while True:
        frac = (time.time() - t0) / T
        if frac >= 1.0: break
        set_lr(opt, frac)
        if frac >= next_refresh:
            with torch.no_grad():
                Z = enc(clean_view(Xt))
                d = torch.cdist(Z, Z); d.fill_diagonal_(float('inf'))
                nbr = torch.cat([torch.arange(N)[:, None], d.topk(K, largest=False).indices], 1)
            next_refresh = frac + REFRESH
        idx = torch.randint(0, N, (256,), generator=gen)
        j = nbr[idx, torch.randint(0, K + 1, (256,), generator=gen)]
        zc = enc(make_view(Xt[idx], gen, n_drop=(4, 8)))  # context: masked, shifted view of image i
        zt = enc(clean_view(Xt[j]))                       # target: clean latent of i or a latent-space neighbour
        loss_pred = F.mse_loss(pred(zc), zt)
        loss = (1 - lam) * loss_pred + lam * (0.75 * sigreg(zt) + 0.25 * sigreg(zc, n_dirs=16))
        opt.zero_grad(); loss.backward(); opt.step()
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32))
            return enc(clean_view(x)).numpy()
    return encode
