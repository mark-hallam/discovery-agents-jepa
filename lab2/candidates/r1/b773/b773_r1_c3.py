# IDEA: Cross-image latent prediction: besides predicting the other view of the same image, the predictor also predicts the embedding of a view of a nearest neighbour mined in the learned embedding space (refreshed during training). Augmentations alone cannot link different handwriting of the same digit; neighbour targets should, which is what a 10-label-per-class probe needs.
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

def make_view(x, gen, n_drop=4, shift=True):
    # Vectorised: per-sample random shift by up to 1 pixel, then drop n_drop of 16 2x2 patches.
    B = x.shape[0]
    img = x.view(B, 8, 8)
    if shift:
        p = F.pad(img, (1, 1, 1, 1))
        dx = torch.randint(0, 3, (B,), generator=gen); dy = torch.randint(0, 3, (B,), generator=gen)
        ar = torch.arange(8)
        rows = (dy[:, None] + ar[None, :])[:, :, None].expand(B, 8, 8)
        cols = (dx[:, None] + ar[None, :])[:, None, :].expand(B, 8, 8)
        img = p[torch.arange(B)[:, None, None], rows, cols]
    keep = torch.ones(B, 16)
    if n_drop > 0:
        idx = torch.rand(B, 16, generator=gen).argsort(1)[:, :n_drop]
        keep.scatter_(1, idx, 0.0)
    mask = keep.view(B, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3).view(B, 8, 8)
    img = img * mask
    return torch.cat([img.reshape(B, 64), mask.reshape(B, 64)], 1)

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
    def forward(self, v): return self.net(v)

def set_lr(opt, frac, base=1e-3, warm=0.03):
    lr = base * (frac / warm if frac < warm else 0.5 * (1 + math.cos(math.pi * min(1.0, (frac - warm) / (1 - warm)))) * 0.98 + 0.02)
    for g in opt.param_groups: g['lr'] = lr

def make_encode(enc):
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32))
            v = torch.cat([x, torch.ones_like(x)], 1)
            return enc(v).numpy()
    return encode

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); pred = nn.Sequential(nn.Linear(EMB_DIM, 64), nn.GELU(), nn.Linear(64, EMB_DIM))
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X); N = len(Xt); lam = 0.05; t0 = time.time(); T = time_budget_s * 0.85
    B, K = 256, 4
    nn_idx = None; steps = 0; last_refresh = -1.0
    clean = torch.cat([Xt, torch.ones_like(Xt)], 1)
    while True:
        el = time.time() - t0
        if el >= T: break
        frac = el / T
        set_lr(opt, frac)
        # after a warm-up, re-mine K nearest neighbours in the current embedding space ~20 times
        if frac > 0.25 and frac - last_refresh > 0.035:
            with torch.no_grad():
                Z = enc(clean); d = torch.cdist(Z, Z); d.fill_diagonal_(float('inf'))
                nn_idx = d.topk(K, largest=False).indices
            last_refresh = frac
        idx = torch.randint(0, N, (B,), generator=gen)
        b = Xt[idx]
        if nn_idx is None:
            za, zb = enc(make_view(b, gen)), enc(make_view(b, gen))
            loss_pred = F.mse_loss(pred(za), zb) + F.mse_loss(pred(zb), za)
            loss_sig = (sigreg(za) + sigreg(zb)) / 2
        else:
            nb = Xt[nn_idx[idx, torch.randint(0, K, (B,), generator=gen)]]
            z = enc(torch.cat([make_view(b, gen), make_view(b, gen), make_view(nb, gen)], 0))
            za, zb, zn = z[:B], z[B:2 * B], z[2 * B:]
            w = min(1.0, (frac - 0.25) / 0.15) * 0.5
            loss_pred = F.mse_loss(pred(za), zb) + F.mse_loss(pred(zb), za)
            loss_pred = loss_pred + w * (F.mse_loss(pred(za), zn) + F.mse_loss(pred(zn), za))
            loss_sig = (sigreg(za) + sigreg(zb) + sigreg(zn)) / 3
        loss = (1 - lam) * loss_pred + lam * loss_sig
        opt.zero_grad(); loss.backward(); opt.step(); steps += 1
    return make_encode(enc)
