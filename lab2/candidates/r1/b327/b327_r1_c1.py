# IDEA: Asymmetric data2vec-style JEPA: a heavily masked, shifted context view predicts the EMA target encoder's embedding of the CLEAN unmasked image, so the representation used at test time (clean input) is exactly what the loss shapes; encode() uses the EMA weights.
# TAGS: target-encoder, views, masking, optimisation
import time, copy, math, numpy as np, torch, torch.nn as nn, torch.nn.functional as F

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
    img = F.pad(x.view(B, 1, 8, 8), (1, 1, 1, 1))
    dx = torch.randint(0, 3, (B,), generator=gen); dy = torch.randint(0, 3, (B,), generator=gen)
    ar = torch.arange(8)
    rows = (dy[:, None] + ar[None, :])[:, :, None].expand(B, 8, 8)
    cols = (dx[:, None] + ar[None, :])[:, None, :].expand(B, 8, 8)
    return img[torch.arange(B)[:, None, None], 0, rows, cols].reshape(B, 64)

def patch_mask(B, n_drop, gen):
    # n_drop: int or (B,) tensor; drops that many of the 16 2x2 patches per sample (vectorised)
    rank = torch.rand(B, 16, generator=gen).argsort(1).argsort(1)
    nd = n_drop if torch.is_tensor(n_drop) else torch.full((B,), n_drop)
    keep = (rank >= nd[:, None]).float()
    return keep.view(B, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3).reshape(B, 64)

def clean_input(x):
    return torch.cat([x, torch.ones_like(x)], 1)

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
    def forward(self, v): return self.net(v)

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); tgt = copy.deepcopy(enc)
    for p in tgt.parameters(): p.requires_grad_(False)
    pred = nn.Sequential(nn.Linear(EMB_DIM, 128), nn.GELU(), nn.Linear(128, EMB_DIM))
    params = list(enc.parameters()) + list(pred.parameters())
    opt = torch.optim.AdamW(params, lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X); lam = 0.05; t0 = time.time(); budget = time_budget_s * 0.85; B = 256
    while True:
        frac = (time.time() - t0) / budget
        if frac >= 1: break
        for g in opt.param_groups: g['lr'] = 1e-3 * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * frac)))
        b = Xt[torch.randint(0, len(Xt), (B,), generator=gen)]
        with torch.no_grad():
            zt = tgt(clean_input(b))                           # target: clean, unshifted image
        # two context views per image, 4..10 of 16 patches dropped
        loss_pred = 0.; reg = 0.
        for _ in range(2):
            m = patch_mask(B, torch.randint(4, 11, (B,), generator=gen), gen)
            zc = enc(torch.cat([shift(b, gen) * m, m], 1))
            loss_pred = loss_pred + F.mse_loss(pred(zc), zt) / 2
            reg = reg + sigreg(zc) / 2
        # the online encoder also sees clean inputs, regularised to stay Gaussian (anti-collapse for the target path)
        reg = (reg + sigreg(enc(clean_input(b)))) / 2
        loss = (1 - lam) * loss_pred + lam * reg
        opt.zero_grad(); loss.backward(); opt.step()
        mom = 0.99 + 0.009 * min(frac, 1.0)
        with torch.no_grad():
            for pt_, po in zip(tgt.parameters(), enc.parameters()): pt_.mul_(mom).add_(po, alpha=1 - mom)
    tgt.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32))
            return tgt(clean_input(x)).numpy()
    return encode
