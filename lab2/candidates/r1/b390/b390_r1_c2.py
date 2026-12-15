# IDEA: Question "a positive pair is two augmentations of the SAME image": after a warm-up, half the prediction targets are the latent of a masked view of a DIFFERENT image, a latent nearest neighbour (mutual-kNN graph, refreshed periodically, borrowed from graph/manifold learning). This pulls same-class images together, which is what a 10-shot linear probe needs.
# TAGS: data-use, views, objective, other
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

_ROW = torch.arange(8).view(1, 8, 1)
_COL = torch.arange(8).view(1, 1, 8)

def shift(x, gen):
    # per-sample random shift by up to 1 pixel (vectorised)
    B = x.shape[0]
    img = F.pad(x.view(B, 8, 8), (1, 1, 1, 1))
    dy = torch.randint(0, 3, (B, 1, 1), generator=gen); dx = torch.randint(0, 3, (B, 1, 1), generator=gen)
    idx = (_ROW + dy) * 10 + (_COL + dx)
    return img.reshape(B, 100).gather(1, idx.reshape(B, 64))

def patch_mask(B, n_drop, gen):
    # (B,64) 0/1 pixel mask dropping n_drop (int or (B,1) tensor) of 16 2x2 patches, plus (B,16) patch mask
    rank = torch.rand(B, 16, generator=gen).argsort(1).argsort(1)
    keep = (rank >= n_drop).float()
    pix = keep.view(B, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3).reshape(B, 64)
    return pix, keep

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
    def forward(self, v): return self.net(v)

def clean(x): return torch.cat([x, torch.ones_like(x)], 1)

def make_encode(enc):
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32))
            return enc(clean(x)).numpy()
    return encode

def set_lr(opt, frac, base=1e-3):
    lr = base * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(frac, 1.0))))
    for g in opt.param_groups: g['lr'] = lr

def knn_graph(enc, Xt, k):
    # neighbours in the current latent space, averaged over the 9 shifts would be costly; use clean views
    with torch.no_grad():
        z = enc(clean(Xt)); z = F.normalize(z - z.mean(0), dim=1)
        s = z @ z.T; s.fill_diagonal_(-2)
        return s.topk(k, dim=1).indices                          # (N,k)

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); pred = nn.Sequential(nn.Linear(EMB_DIM, 64), nn.GELU(), nn.Linear(64, EMB_DIM))
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X); N = len(Xt); lam = 0.05; t0 = time.time(); B = 256; T = time_budget_s * 0.85
    K = 4; nn_idx = None; last_refresh = -1.0; warm = 0.25; every = 0.05

    def view(x):
        m, _ = patch_mask(x.shape[0], 4, gen)
        return torch.cat([shift(x, gen) * m, m], 1)

    while True:
        el = time.time() - t0
        if el >= T: break
        frac = el / T; set_lr(opt, frac)
        if frac >= warm and frac - last_refresh >= every:
            nn_idx = knn_graph(enc, Xt, K); last_refresh = frac
        i = torch.randint(0, N, (B,), generator=gen); j = i.clone()
        if nn_idx is not None:
            pick = nn_idx[i, torch.randint(0, K, (B,), generator=gen)]
            # keep only mutual neighbours (cleaner graph), for half of the batch
            mutual = (nn_idx[pick] == i.unsqueeze(1)).any(1)
            use = mutual & (torch.rand(B, generator=gen) < 0.5)
            j = torch.where(use, pick, i)
        za, zb = enc(view(Xt[i])), enc(view(Xt[j]))
        loss_pred = F.mse_loss(pred(za), zb) + F.mse_loss(pred(zb), za)
        loss = (1 - lam) * loss_pred + lam * (sigreg(za) + sigreg(zb)) / 2
        opt.zero_grad(); loss.backward(); opt.step()
    return make_encode(enc)
