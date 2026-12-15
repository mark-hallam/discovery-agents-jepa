# IDEA: Drop the assumption that both views must come from the same image: half of the prediction targets are a view of a *neighbouring* image (shift-tolerant pixel kNN candidates, re-ranked by the current learned embedding), so latent prediction pulls same-digit images together, which is what a 10-shot probe needs.
# TAGS: views, data-use, objective, optimisation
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

_BASE = (torch.arange(8).view(8, 1) * 10 + torch.arange(8).view(1, 8)).reshape(1, 64)

def shift_imgs(x, dx, dy):
    # x: (B,64); dx, dy: (B,) ints in {0,1,2}; per-sample shift by up to 1 pixel (vectorised)
    B = x.shape[0]
    p = F.pad(x.view(B, 1, 8, 8), (1, 1, 1, 1)).reshape(B, 100)
    return p.gather(1, _BASE + (dy * 10 + dx).view(B, 1))

def make_view(x, gen, n_drop=4):
    # Per-sample random shift, then drop n_drop of 16 2x2 patches. Returns (B,128) = [img, mask].
    B = x.shape[0]
    dx = torch.randint(0, 3, (B,), generator=gen); dy = torch.randint(0, 3, (B,), generator=gen)
    img = shift_imgs(x, dx, dy)
    order = torch.rand(B, 16, generator=gen).argsort(1)
    keep = (order >= n_drop).float()
    mask = keep.view(B, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3).reshape(B, 64)
    return torch.cat([img * mask, mask], 1)

def clean_view(x):
    return torch.cat([x, torch.ones_like(x)], 1)

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
    def forward(self, v): return self.net(v)

def set_lr(opt, frac, base=1e-3):
    # time-based schedule: short warmup then cosine decay over the wall-clock budget
    lr = base * min(1.0, frac / 0.03 + 0.05) * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(frac, 1.0))))
    for g in opt.param_groups: g["lr"] = lr

def knn_candidates(Xt, k=10):
    # Shift-tolerant pixel distances: min over the 9 one-pixel shifts of the other image. Used only to choose view pairs.
    N = Xt.shape[0]; sq = (Xt ** 2).sum(1)
    best = torch.full((N, N), float("inf"))
    for dy in range(3):
        for dx in range(3):
            S = shift_imgs(Xt, torch.full((N,), dx), torch.full((N,), dy))
            d = sq.view(N, 1) + (S ** 2).sum(1).view(1, N) - 2 * Xt @ S.t()
            best = torch.minimum(best, d)
    best = torch.minimum(best, best.t()); best.fill_diagonal_(float("inf"))
    return best.topk(k, dim=1, largest=False).indices          # (N, k)

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    t0 = time.time()
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); pred = nn.Sequential(nn.Linear(EMB_DIM, 64), nn.GELU(), nn.Linear(64, EMB_DIM))
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X).float(); N = len(Xt); lam = 0.05; steps = 0
    K_CAND, K_USE = 10, 4
    cand = knn_candidates(Xt, K_CAND)
    nbrs = cand[:, :K_USE].clone()
    budget = time_budget_s * 0.85
    while True:
        frac = (time.time() - t0) / budget
        if frac >= 1.0: break
        set_lr(opt, frac)
        if steps > 0 and steps % 150 == 0 and frac > 0.15:
            # re-rank the pixel candidates with the learned embedding (bootstrapped neighbourhood graph)
            with torch.no_grad():
                Z = enc(clean_view(Xt)); Z = F.normalize(Z - Z.mean(0), dim=1)
                sim = (Z.unsqueeze(1) * Z[cand]).sum(-1)                      # (N, K_CAND)
                nbrs = cand.gather(1, sim.topk(K_USE, dim=1).indices)
        idx = torch.randint(0, N, (256,), generator=gen)
        b = Xt[idx]
        # partner: with prob p_nb a neighbour image, else the image itself; p_nb ramps up after warmup
        p_nb = 0.5 * min(1.0, frac / 0.1)
        pick = nbrs[idx, torch.randint(0, K_USE, (256,), generator=gen)]
        use_nb = torch.rand(256, generator=gen) < p_nb
        partner = Xt[torch.where(use_nb, pick, idx)]
        za, zb = enc(make_view(b, gen)), enc(make_view(partner, gen))
        loss_pred = F.mse_loss(pred(za), zb) + F.mse_loss(pred(zb), za)
        loss = (1 - lam) * loss_pred + lam * (sigreg(za) + sigreg(zb)) / 2
        opt.zero_grad(); loss.backward(); opt.step(); steps += 1
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32))
            return enc(clean_view(x)).numpy()
    return encode
