# IDEA: Rewire the augmentation graph: half the time the "other view" is a masked/shifted view of one of the image's 5 nearest pixel-space neighbours, so the predictor must map an image's latent to a semantically related image's latent. JEPA+Gaussian reg ~ spectral embedding of the view graph; 1-pixel shifts leave that graph nearly disconnected, neighbour edges make class clusters its top eigenfunctions.
# TAGS: views, data-use
import time, numpy as np, torch, torch.nn as nn, torch.nn.functional as F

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

def make_view(x, gen):
    # x: (B, 64). Per-sample random shift by up to 1 pixel, then drop 4 of 16 2x2 patches (vectorized).
    B = x.shape[0]
    img = F.pad(x.view(B, 1, 8, 8), (1, 1, 1, 1))
    shifts = torch.stack([img[:, :, dy:dy + 8, dx:dx + 8].reshape(B, 64) for dy in range(3) for dx in range(3)], 1)
    sel = torch.randint(0, 9, (B,), generator=gen)
    img = shifts[torch.arange(B), sel]
    drop = torch.rand(B, 16, generator=gen).argsort(1)[:, :4]
    keep = torch.ones(B, 16); keep.scatter_(1, drop, 0.0)
    mask = keep.view(B, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3).reshape(B, 64)
    return torch.cat([img * mask, mask], 1)

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
    def forward(self, v): return self.net(v)

def neighbours(Xt, k=5):
    # Pairing graph only (used to choose training partners, never as the embedding).
    Xc = Xt - Xt.mean(1, keepdim=True)
    Xn = Xc / (Xc.norm(dim=1, keepdim=True) + 1e-6)
    S = Xn @ Xn.T
    S.fill_diagonal_(-1e9)
    return S.topk(k, dim=1).indices

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    t0 = time.time()
    enc = Encoder(); pred = nn.Sequential(nn.Linear(EMB_DIM, 64), nn.GELU(), nn.Linear(64, EMB_DIM))
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(np.asarray(X, dtype=np.float32)); N = len(Xt)
    nbr = neighbours(Xt, 5)
    lam = 0.05; steps = 0; p_nbr = 0.5
    while time.time() - t0 < time_budget_s * 0.8 and steps < 3000:
        idx = torch.randint(0, N, (256,), generator=gen)
        pick = nbr[idx, torch.randint(0, nbr.shape[1], (256,), generator=gen)]
        use = torch.rand(256, generator=gen) < p_nbr
        idx_b = torch.where(use, pick, idx)
        za, zb = enc(make_view(Xt[idx], gen)), enc(make_view(Xt[idx_b], gen))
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
