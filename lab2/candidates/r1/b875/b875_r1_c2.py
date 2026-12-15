# IDEA: Drop the assumption that the two views must come from the same image: after a warm-up, the target view is an augmentation of one of the image's nearest neighbours in the encoder's own latent space (graph refreshed during training), so latent prediction is run along the data manifold (a diffusion-map-like operator) and pulls same-digit images together, which is what a 10-label probe needs.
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

def shift_all(img):
    # img: (B, C, 8, 8) -> (9, B, C, 8, 8): all shifts by up to 1 pixel, zero filled
    p = F.pad(img, (1, 1, 1, 1))
    return torch.stack([p[:, :, dy:dy + 8, dx:dx + 8] for dy in range(3) for dx in range(3)], 0)

def make_view(x, gen, n_drop=4):
    # x: (B, 64). Per-sample random shift by up to 1 pixel, then drop n_drop of 16 2x2 patches (vectorised).
    B = x.shape[0]
    s = shift_all(x.view(B, 1, 8, 8))
    idx = torch.randint(0, 9, (B,), generator=gen)
    img = s[idx, torch.arange(B)]
    if n_drop > 0:
        keep = (torch.rand(B, 16, generator=gen).argsort(1) >= n_drop).float()
    else:
        keep = torch.ones(B, 16)
    mask = keep.view(B, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3)
    img = img * mask
    return torch.cat([img.reshape(B, 64), mask.reshape(B, 64)], 1)

class MLP(nn.Module):
    def __init__(self, h=256):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, h), nn.GELU(), nn.Linear(h, h), nn.GELU(), nn.Linear(h, EMB_DIM))
    def forward(self, v): return self.net(v)

def set_lr(opt, frac, base=1e-3):
    lr = base * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(1.0, frac))))
    for g in opt.param_groups: g['lr'] = lr

def knn(enc, Xt, k):
    with torch.no_grad():
        z = enc(torch.cat([Xt, torch.ones_like(Xt)], 1))
        z = (z - z.mean(0)) / (z.std(0) + 1e-6)
        d = torch.cdist(z, z); d.fill_diagonal_(float('inf'))
        return d.topk(k, largest=False).indices          # (N, k)

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    _t0 = time.time()
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = MLP(256); pred = nn.Sequential(nn.Linear(EMB_DIM, 64), nn.GELU(), nn.Linear(64, EMB_DIM))
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X); N = len(Xt); lam = 0.05; t0 = _t0; T = time_budget_s * 0.8
    K = 4; nbr = None; last_refresh = -1e9; steps = 0
    warm = 0.25
    while True:
        el = time.time() - t0
        if el >= T: break
        frac = el / T
        set_lr(opt, frac)
        if frac > warm and steps - last_refresh >= 150:
            nbr = knn(enc, Xt, K); last_refresh = steps
        i = torch.randint(0, N, (256,), generator=gen)
        j = i.clone()
        if nbr is not None:
            # with prob 0.6 the target is a latent-space neighbour instead of the image itself
            use = torch.rand(256, generator=gen) < 0.6
            pick = nbr[i, torch.randint(0, K, (256,), generator=gen)]
            j = torch.where(use, pick, i)
        za, zb = enc(make_view(Xt[i], gen)), enc(make_view(Xt[j], gen))
        loss_pred = F.mse_loss(pred(za), zb) + F.mse_loss(pred(zb), za)
        loss = (1 - lam) * loss_pred + lam * (sigreg(za) + sigreg(zb)) / 2
        opt.zero_grad(); loss.backward(); opt.step(); steps += 1
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32))
            v = torch.cat([x, torch.ones_like(x)], 1)
            return enc(v).numpy()
    return encode
