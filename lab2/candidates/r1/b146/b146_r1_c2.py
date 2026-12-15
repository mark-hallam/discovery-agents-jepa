# IDEA: Assumption broken: "the prediction target must come from the same image". Borrowing mutual-nearest-neighbour matching from single-cell genomics, after a warm-up the predictor must also predict the embedding of a DIFFERENT image that is a mutual nearest neighbour in the current learned latent space, pulling same-class images together, which is what a 10-label probe needs.
# TAGS: objective, data-use, views, optimisation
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
    # per-sample random shift by up to 1 pixel (vectorised over the 9 possible shifts)
    B = x.shape[0]
    img = F.pad(x.view(B, 1, 8, 8), (1, 1, 1, 1))
    s = torch.randint(0, 9, (B,), generator=gen)
    out = torch.empty(B, 1, 8, 8)
    for k in range(9):
        m = s == k
        if m.any():
            dy, dx = k // 3, k % 3
            out[m] = img[m][:, :, dy:dy + 8, dx:dx + 8]
    return out

def make_view(x, gen, lo=4, hi=4):
    # shift, then drop between lo and hi (inclusive) of the 16 2x2 patches, per sample
    B = x.shape[0]
    img = shift(x, gen)
    rank = torch.rand(B, 16, generator=gen).argsort(1).argsort(1)
    k = torch.randint(lo, hi + 1, (B, 1), generator=gen)
    keep = (rank >= k).float()
    mask = keep.view(B, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3)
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
    # cosine schedule driven by the fraction of the time budget used
    lr = base * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(frac, 1.0))))
    for g in opt.param_groups: g['lr'] = lr

def make_encode(enc):
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32))
            return enc(clean_view(x)).numpy()
    return encode

def mutual_nn(enc, Xt, k=4):
    # mutual k-nearest-neighbour table in the current learned embedding; -1 where there is none
    with torch.no_grad():
        z = enc(clean_view(Xt)); z = F.normalize(z - z.mean(0), dim=1)
        s = z @ z.T; s.fill_diagonal_(-2.0)
        nn_idx = s.topk(k, dim=1).indices               # (N, k)
        N = z.shape[0]
        A = torch.zeros(N, N, dtype=torch.bool); A[torch.arange(N).unsqueeze(1), nn_idx] = True
        M = A & A.T
        mutual = M[torch.arange(N).unsqueeze(1), nn_idx]  # (N, k) which of my neighbours are mutual
        nn_idx = torch.where(mutual, nn_idx, torch.full_like(nn_idx, -1))
    return nn_idx

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); pred = nn.Sequential(nn.Linear(EMB_DIM, 64), nn.GELU(), nn.Linear(64, EMB_DIM))
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X); lam = 0.05; t0 = time.time(); T = time_budget_s * 0.75; steps = 0
    table = None; warm = 0.3; K = 4
    while True:
        el = time.time() - t0
        if el >= T: break
        frac = el / T; set_lr(opt, frac)
        idx = torch.randint(0, len(Xt), (256,), generator=gen)
        b = Xt[idx]
        za, zb = enc(make_view(b, gen)), enc(make_view(b, gen))
        loss_pred = F.mse_loss(pred(za), zb) + F.mse_loss(pred(zb), za)
        if frac > warm:
            if table is None or steps % 60 == 0:
                table = mutual_nn(enc, Xt, K)
            pick = table[idx, torch.randint(0, K, (256,), generator=gen)]
            has = pick >= 0
            if has.sum() > 8:
                zn = enc(make_view(Xt[pick[has]], gen))    # a view of a different, neighbouring image
                w = 0.5 * min(1.0, (frac - warm) / 0.2)
                loss_pred = loss_pred + w * (F.mse_loss(pred(za[has]), zn) + F.mse_loss(pred(zn), za[has]))
        loss = (1 - lam) * loss_pred + lam * (sigreg(za) + sigreg(zb)) / 2
        opt.zero_grad(); loss.backward(); opt.step(); steps += 1
    return make_encode(enc)
