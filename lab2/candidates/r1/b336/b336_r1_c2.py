# IDEA: Drop the assumption that the two views must come from the same image: after a warm-up, the predictor must predict the embedding of a view of one of the image's nearest neighbours in the encoder's own latent space (graph refreshed during training), so the invariance learned is to within-class variation, not just shift/mask.
# TAGS: data-use, views, objective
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

def shift(x, gen):
    # per-sample random shift by up to 1 pixel (vectorised)
    B = x.shape[0]
    img = F.pad(x.view(B, 8, 8), (1, 1, 1, 1))
    win = img.unfold(1, 8, 1).unfold(2, 8, 1)          # (B,3,3,8,8)
    dy = torch.randint(0, 3, (B,), generator=gen); dx = torch.randint(0, 3, (B,), generator=gen)
    return win[torch.arange(B), dy, dx].reshape(B, 64)

def mask_view(img, gen, lo, hi):
    # drop between lo and hi (inclusive) of the 16 2x2 patches, per sample; append mask channel
    B = img.shape[0]
    rank = torch.rand(B, 16, generator=gen).argsort(1).argsort(1)
    n_drop = torch.randint(lo, hi + 1, (B, 1), generator=gen)
    keep = (rank >= n_drop).float()
    mask = keep.view(B, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3).reshape(B, 64)
    return torch.cat([img * mask, mask], 1)

def clean_view(img):
    return torch.cat([img, torch.ones_like(img)], 1)

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
    def forward(self, v): return self.net(v)

def set_lr(opt, frac, base=1e-3):
    lr = base * max(0.05, 0.5 * (1 + math.cos(math.pi * min(1.0, frac))))
    for g in opt.param_groups: g['lr'] = lr

def make_encode(enc):
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32))
            return enc(clean_view(x)).numpy()
    return encode

def knn_graph(enc, Xt, k):
    with torch.no_grad():
        z = enc(clean_view(Xt))
        z = (z - z.mean(0)) / (z.std(0) + 1e-6)
        z = F.normalize(z, dim=1)
        s = z @ z.t(); s.fill_diagonal_(-2.0)
        return s.topk(k, dim=1).indices                    # (N,k)

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); pred = nn.Sequential(nn.Linear(EMB_DIM, 64), nn.GELU(), nn.Linear(64, EMB_DIM))
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X.astype(np.float32)); N = len(Xt)
    lam = 0.05; t0 = time.time(); T = time_budget_s * 0.8; steps = 0
    warm = 0.2; k = 4; nn_idx = None; last_refresh = -1.0
    while True:
        el = time.time() - t0
        if el >= T: break
        frac = el / T
        set_lr(opt, frac)
        idx = torch.randint(0, N, (256,), generator=gen)
        partner = idx
        if frac > warm:
            if nn_idx is None or frac - last_refresh > 0.05:
                nn_idx = knn_graph(enc, Xt, k); last_refresh = frac
            pick = nn_idx[idx, torch.randint(0, k, (256,), generator=gen)]
            use = torch.rand(256, generator=gen) < 0.6
            partner = torch.where(use, pick, idx)
        a, b = Xt[idx], Xt[partner]
        za = enc(mask_view(shift(a, gen), gen, 4, 4)); zb = enc(mask_view(shift(b, gen), gen, 4, 4))
        loss_pred = F.mse_loss(pred(za), zb) + F.mse_loss(pred(zb), za)
        loss = (1 - lam) * loss_pred + lam * (sigreg(za) + sigreg(zb)) / 2
        opt.zero_grad(); loss.backward(); opt.step(); steps += 1
    return make_encode(enc)
