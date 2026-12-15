# IDEA: Nearest-neighbour latent targets: after a warm-up, each view predicts the embedding of a view of a DIFFERENT image, its nearest neighbour in the current (EMA-encoder) latent space, as well as its own second view. Pulling latent neighbours together should make classes tighter clusters, which is what a 10-shot linear probe needs.
# TAGS: data-use, objective, target-encoder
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

def shift(x, gen, max_s=1):
    # per-sample random shift by up to max_s pixels (vectorised)
    B = x.shape[0]; P = max_s
    img = F.pad(x.view(B, 8, 8), (P, P, P, P))
    dy = torch.randint(0, 2 * P + 1, (B,), generator=gen); dx = torch.randint(0, 2 * P + 1, (B,), generator=gen)
    ar = torch.arange(8)
    rows = (dy[:, None] + ar)[:, :, None].expand(B, 8, 8)
    cols = (dx[:, None] + ar)[:, None, :].expand(B, 8, 8)
    return img[torch.arange(B)[:, None, None], rows, cols]          # (B, 8, 8)

def patch_mask(B, n_drop, gen):
    # drop n_drop (int or (B,) tensor) of 16 2x2 patches per sample; returns (B, 64) keep mask
    rank = torch.rand(B, 16, generator=gen).argsort(1).argsort(1)
    nd = n_drop if torch.is_tensor(n_drop) else torch.full((B,), n_drop)
    keep = (rank >= nd[:, None]).float()
    return keep.view(B, 4, 4).repeat_interleave(2, 1).repeat_interleave(2, 2).reshape(B, 64)

def make_view(x, gen, n_drop=4, max_s=1):
    B = x.shape[0]
    img = shift(x, gen, max_s).reshape(B, 64)
    mask = patch_mask(B, n_drop, gen) if (torch.is_tensor(n_drop) or n_drop > 0) else torch.ones(B, 64)
    return torch.cat([img * mask, mask], 1)

class Encoder(nn.Module):
    def __init__(self, h=256):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, h), nn.GELU(), nn.Linear(h, h), nn.GELU(), nn.Linear(h, EMB_DIM))
    def forward(self, v): return self.net(v)

def make_encode(enc):
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32))
            v = torch.cat([x, torch.ones_like(x)], 1)
            return enc(v).numpy()
    return encode

def set_lr(opt, base, frac, warm=0.03):
    lr = base * (frac / warm if frac < warm else 0.5 * (1 + math.cos(math.pi * min(1.0, (frac - warm) / (1 - warm)))) * 0.98 + 0.02)
    for g in opt.param_groups: g['lr'] = lr

import copy

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); pred = nn.Sequential(nn.Linear(EMB_DIM, 64), nn.GELU(), nn.Linear(64, EMB_DIM))
    ema = copy.deepcopy(enc)
    for p in ema.parameters(): p.requires_grad_(False)
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X); N = len(Xt); lam = 0.05; t0 = time.time(); B = 256; lim = time_budget_s * 0.85
    clean = torch.cat([Xt, torch.ones_like(Xt)], 1)
    K = 4; nn_idx = None; last_refresh = -1.0; steps = 0
    while True:
        el = time.time() - t0
        if el >= lim: break
        frac = el / lim
        set_lr(opt, 2e-3, frac)
        # refresh the neighbour table from the EMA encoder (after 30% warm-up, then every 5% of budget)
        if frac > 0.30 and frac - last_refresh > 0.05:
            with torch.no_grad():
                zf = ema(clean); zf = F.normalize(zf - zf.mean(0), dim=1)
                sim = zf @ zf.T; sim.fill_diagonal_(-2.0)
                nn_idx = sim.topk(K, dim=1).indices                     # (N, K)
            last_refresh = frac
        idx = torch.randint(0, N, (B,), generator=gen)
        b = Xt[idx]
        if nn_idx is None:
            v = torch.cat([make_view(b, gen), make_view(b, gen)])
            z = enc(v); za, zb = z[:B], z[B:]
            loss_pred = F.mse_loss(pred(za), zb) + F.mse_loss(pred(zb), za)
            reg = (sigreg(za) + sigreg(zb)) / 2
        else:
            pick = nn_idx[idx, torch.randint(0, K, (B,), generator=gen)]
            nb = Xt[pick]
            v = torch.cat([make_view(b, gen), make_view(b, gen), make_view(nb, gen)])
            z = enc(v); za, zb, zn = z[:B], z[B:2 * B], z[2 * B:]
            w = min(1.0, (frac - 0.30) / 0.2) * 0.5                     # ramp neighbour weight to 0.5
            own = F.mse_loss(pred(za), zb) + F.mse_loss(pred(zb), za)
            nbr = F.mse_loss(pred(za), zn) + F.mse_loss(pred(zn), za) + F.mse_loss(pred(zb), zn) + F.mse_loss(pred(zn), zb)
            loss_pred = (1 - w) * own + w * 0.5 * nbr
            reg = (sigreg(za) + sigreg(zb) + sigreg(zn)) / 3
        loss = (1 - lam) * loss_pred + lam * reg
        opt.zero_grad(); loss.backward(); opt.step(); steps += 1
        with torch.no_grad():
            m = min(0.99, steps / (steps + 10.0))
            for pe, po in zip(ema.parameters(), enc.parameters()): pe.mul_(m).add_(po.detach(), alpha=1 - m)
    return make_encode(enc)
