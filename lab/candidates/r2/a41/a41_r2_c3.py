# IDEA: Let the unlabeled set feed itself: besides the usual two masked/shifted views of one image, the target view is, with probability rising 0->0.5, a masked/shifted view of one of the image's 5 nearest neighbours in shift-tolerant pixel distance (computed once from X; NNCLR-style pairing). Predicting a neighbour's latent pulls same-digit images together, which is what a 10-shot linear probe needs, while the encoder stays fully learned.
# TAGS: views, data-use, objective, target-encoder
import time, math, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
try:
    import torch._dynamo  # optimizer.step() lazily imports this on first call; pay it at load time
except Exception:
    pass

EMB_DIM = 16

def sigreg(z, n_dirs=64, n_t=17):
    # Epps-Pulley statistic of random 1-D projections against N(0,1)
    D = z.shape[1]
    A = torch.randn(D, n_dirs, device=z.device); A = A / A.norm(dim=0, keepdim=True)
    p = z @ A                                     # (N, n_dirs)
    t = torch.linspace(-5, 5, n_t, device=z.device)
    pt = p.unsqueeze(-1) * t                      # (N, n_dirs, n_t)
    re = torch.cos(pt).mean(0); im = torch.sin(pt).mean(0)
    target = torch.exp(-0.5 * t ** 2)
    err = (re - target) ** 2 + im ** 2
    w = torch.exp(-0.5 * t ** 2)
    return torch.trapezoid(err * w, t, dim=-1).mean() * z.shape[0]

def make_view(x, gen, n_drop=4):
    # Vectorised: per-sample random shift by up to 1 pixel, then drop n_drop of 16 2x2 patches per sample.
    B = x.shape[0]
    img = F.pad(x.view(B, 1, 8, 8), (1, 1, 1, 1)).reshape(B, 100)
    dx = torch.randint(0, 3, (B,), generator=gen); dy = torch.randint(0, 3, (B,), generator=gen)
    r = torch.arange(8)
    idx = (dy[:, None, None] + r[None, :, None]) * 10 + dx[:, None, None] + r[None, None, :]
    img = torch.gather(img, 1, idx.reshape(B, 64))
    keep = (torch.rand(B, 16, generator=gen).argsort(1) >= n_drop).float()
    m = keep.view(B, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3).reshape(B, 64)
    return torch.cat([img * m, m], 1)

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
    def forward(self, v): return self.net(v)

def neighbours(Xt, k=5):
    # Shift-tolerant pixel-space nearest neighbours (min distance over the 9 one-pixel shifts). Used only to pair views.
    N = Xt.shape[0]
    pad = F.pad(Xt.view(N, 1, 8, 8), (1, 1, 1, 1))
    D = None
    for dy in range(3):
        for dx in range(3):
            Xs = pad[:, :, dy:dy + 8, dx:dx + 8].reshape(N, 64)
            d = torch.cdist(Xt, Xs)
            D = d if D is None else torch.minimum(D, d)
    D = torch.minimum(D, D.t())
    D.fill_diagonal_(float('inf'))
    return D.topk(k, dim=1, largest=False).indices          # (N, k)

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    t0 = time.time()
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); pred = nn.Sequential(nn.Linear(EMB_DIM, 64), nn.GELU(), nn.Linear(64, EMB_DIM))
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=1e-3, weight_decay=1e-4)
    ema = Encoder(); ema.load_state_dict(enc.state_dict())
    for p in ema.parameters(): p.requires_grad_(False)
    Xt = torch.from_numpy(X).float(); N = len(Xt); K = 5
    with torch.no_grad(): nn_idx = neighbours(Xt, K)
    lam = 0.05; steps = 0; budget = time_budget_s * 0.8
    base_lr = 1e-3; dt_step = 0.0
    while True:
        el = time.time() - t0; frac = el / budget
        if frac >= 1 or el + 2 * dt_step > budget: break
        ts = time.time()
        lr = base_lr * min(1.0, (steps + 1) / 100) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * frac)))
        for g in opt.param_groups: g['lr'] = lr
        p_nb = 0.5 * min(1.0, frac / 0.3)                     # neighbour pairing grows in over the first 30%
        i = torch.randint(0, N, (256,), generator=gen)
        j = nn_idx[i, torch.randint(0, K, (256,), generator=gen)]
        use = torch.rand(256, generator=gen) < p_nb
        j = torch.where(use, j, i)
        za, zb = enc(make_view(Xt[i], gen)), enc(make_view(Xt[j], gen))
        loss_pred = F.mse_loss(pred(za), zb) + F.mse_loss(pred(zb), za)
        loss = (1 - lam) * loss_pred + lam * (sigreg(za) + sigreg(zb)) / 2
        opt.zero_grad(); loss.backward(); opt.step(); steps += 1
        dt_step = max(0.9 * dt_step, time.time() - ts)
        d = min(0.995, (1 + steps) / (10 + steps))
        with torch.no_grad():
            for pe, pm in zip(ema.parameters(), enc.parameters()): pe.mul_(d).add_(pm, alpha=1 - d)
    enc = ema; enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32))
            v = torch.cat([x, torch.ones_like(x)], 1)
            return enc(v).numpy()
    return encode
