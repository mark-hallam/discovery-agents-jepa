# IDEA: Cross-image latent prediction: besides predicting the other view of the same image, the predictor also predicts the embedding of a view of a different image that is a current nearest neighbour in the learned latent space (bank refreshed every 40 steps, after a warm-up). This pulls same-digit images together, which is what a 10-labels-per-class probe needs.
# TAGS: data-use, objective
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

def make_view(x, gen, n_drop=4):
    # Vectorised: per-sample random shift by up to 1 pixel, then drop n_drop of 16 2x2 patches.
    B = x.shape[0]
    img = F.pad(x.view(B, 1, 8, 8), (1, 1, 1, 1))
    allsh = F.unfold(img, 8)                               # (B, 64, 9): the 9 possible shifts
    k = torch.randint(0, 9, (B,), generator=gen)
    img = allsh[torch.arange(B), :, k]                     # (B, 64)
    if n_drop > 0:
        rank = torch.rand(B, 16, generator=gen).argsort(1).argsort(1)
        keep = (rank >= n_drop).float()
    else:
        keep = torch.ones(B, 16)
    mask = keep.view(B, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3).reshape(B, 64)
    return torch.cat([img * mask, mask], 1)

def set_lr(opt, base, frac, warm=0.03):
    # linear warmup then cosine decay, driven by the fraction of the time budget used
    lr = base * frac / warm if frac < warm else base * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(frac, 1.0))))
    for g in opt.param_groups: g['lr'] = lr

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
    def forward(self, v): return self.net(v)

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); pred = nn.Sequential(nn.Linear(EMB_DIM, 64), nn.GELU(), nn.Linear(64, EMB_DIM))
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X); N = len(Xt); lam = 0.05; t0 = time.time(); steps = 0; T = time_budget_s * 0.85
    K = 4; nn_idx = None; clean = torch.cat([Xt, torch.ones_like(Xt)], 1)
    while True:
        frac = (time.time() - t0) / T
        if frac >= 1.0: break
        set_lr(opt, 2e-3, frac)
        use_nn = frac > 0.25
        if use_nn and (nn_idx is None or steps % 40 == 0):
            with torch.no_grad():                                  # refresh latent kNN graph over the unlabeled set
                zb_all = F.normalize(enc(clean), dim=1)
                sim = zb_all @ zb_all.T; sim.fill_diagonal_(-2.0)
                nn_idx = sim.topk(K, dim=1).indices                # (N, K)
        idx = torch.randint(0, N, (256,), generator=gen)
        b = Xt[idx]
        za, zb = enc(make_view(b, gen)), enc(make_view(b, gen))
        pa, pb = pred(za), pred(zb)
        loss_pred = F.mse_loss(pa, zb) + F.mse_loss(pb, za)
        reg = sigreg(za) + sigreg(zb); nreg = 2
        if use_nn:
            pick = torch.randint(0, K, (256,), generator=gen)
            nb = Xt[nn_idx[idx, pick]]
            zn = enc(make_view(nb, gen))
            alpha = 0.5 * min(1.0, (frac - 0.25) / 0.15)           # ramp the cross-image term in
            loss_pred = loss_pred + alpha * (F.mse_loss(pa, zn) + F.mse_loss(pb, zn))
            reg = reg + sigreg(zn); nreg = 3
        loss = (1 - lam) * loss_pred + lam * reg / nreg
        opt.zero_grad(); loss.backward(); opt.step(); steps += 1
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32))
            v = torch.cat([x, torch.ones_like(x)], 1)
            return enc(v).numpy()
    return encode
