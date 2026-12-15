# IDEA: Drop the assumption that the prediction target must come from the same image. After a warm-up, a masked view also predicts the clean latent of its nearest neighbour in the current embedding space (refreshed periodically), so prediction pulls same-class images together: invariance across instances, which is what a 10-label-per-class probe needs, rather than only across augmentations.
# TAGS: data-use, objective, views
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

def make_view(x, gen, drop_lo=4, drop_hi=4):
    # Vectorised. Per-sample random shift by up to 1 pixel, then drop between drop_lo and
    # drop_hi of the 16 2x2 patches (0 = clean view). Returns (B, 128): image and mask.
    B = x.shape[0]
    img = F.pad(x.view(B, 8, 8), (1, 1, 1, 1))
    win = img.unfold(1, 8, 1).unfold(2, 8, 1)             # (B, 3, 3, 8, 8)
    dy = torch.randint(0, 3, (B,), generator=gen); dx = torch.randint(0, 3, (B,), generator=gen)
    img = win[torch.arange(B), dy, dx]                    # (B, 8, 8)
    if drop_hi > 0:
        rank = torch.rand(B, 16, generator=gen).argsort(1).argsort(1)
        k = torch.randint(drop_lo, drop_hi + 1, (B, 1), generator=gen)
        keep = (rank >= k).float()
    else:
        keep = torch.ones(B, 16)
    mask = keep.view(B, 4, 4).repeat_interleave(2, 1).repeat_interleave(2, 2)
    img = img * mask
    return torch.cat([img.reshape(B, 64), mask.reshape(B, 64)], 1)

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
    def forward(self, v): return self.net(v)

def set_lr(opt, frac, base=1e-3, warm=0.03):
    # time-based schedule: short warm-up then cosine decay, so any step speed uses the budget well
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

def neighbours(enc, Xt):
    # nearest other image by cosine similarity of current clean embeddings (learned space, no labels)
    with torch.no_grad():
        z = enc(torch.cat([Xt, torch.ones_like(Xt)], 1))
        z = F.normalize(z - z.mean(0), dim=1)
        s = z @ z.T; s.fill_diagonal_(-2.0)
        return s.argmax(1)

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    t0 = time.time()   # clock starts at entry so one-off start-up cost is inside the budget
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); pred = nn.Sequential(nn.Linear(EMB_DIM, 64), nn.GELU(), nn.Linear(64, EMB_DIM))
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X); lam = 0.05; T = time_budget_s * 0.85
    nn_idx = None; last_refresh = -1.0; warm = 0.3; nn_w = 0.5
    while True:
        frac = (time.time() - t0) / T
        if frac >= 1: break
        set_lr(opt, frac)
        if frac >= warm and frac - last_refresh >= 0.05:       # refresh neighbours ~14 times
            nn_idx = neighbours(enc, Xt); last_refresh = frac
        idx = torch.randint(0, len(Xt), (256,), generator=gen)
        b = Xt[idx]
        za, zb = enc(make_view(b, gen)), enc(make_view(b, gen))
        loss_pred = F.mse_loss(pred(za), zb) + F.mse_loss(pred(zb), za)
        reg = (sigreg(za) + sigreg(zb)) / 2
        if nn_idx is not None:
            zn = enc(make_view(Xt[nn_idx[idx]], gen, 0, 0))    # clean latent of the neighbour image
            loss_pred = loss_pred + nn_w * (F.mse_loss(pred(za), zn) + F.mse_loss(pred(zb), zn))
            reg = (2 * reg + sigreg(zn)) / 3
        loss = (1 - lam) * loss_pred + lam * reg
        opt.zero_grad(); loss.backward(); opt.step()
    return make_encode(enc)
