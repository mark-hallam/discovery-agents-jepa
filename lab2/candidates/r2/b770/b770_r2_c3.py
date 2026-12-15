# IDEA: Borrow spectral graph theory (Laplacian eigenmaps / spectral clustering): replace SIGReg with the spectral-contrastive objective, whose minimiser is the top eigenvectors of the augmentation graph, provably linearly separable when classes are graph clusters; latent prediction (masked views -> clean-image latent through a predictor) stays the main signal, and late in training the graph gains edges to learned-latent mutual nearest neighbours, so the spectral embedding follows the data manifold.
# TAGS: regularizer, objective, data-use, views
import time, copy, numpy as np, torch, torch.nn as nn, torch.nn.functional as F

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

def shifted_bank(Xt):
    # all 9 one-pixel shifts of every image, (9, N, 64)
    N = Xt.shape[0]
    img = F.pad(Xt.view(N, 1, 8, 8), (1, 1, 1, 1))
    return torch.stack([img[:, 0, dy:dy + 8, dx:dx + 8].reshape(N, 64) for dy in range(3) for dx in range(3)])

def make_view(bank, idx, gen, n_drop=4):
    # per-sample random shift, then drop n_drop of 16 2x2 patches (vectorised)
    B = idx.shape[0]
    s = torch.randint(0, 9, (B,), generator=gen)
    x = bank[s, idx]
    r = torch.rand(B, 16, generator=gen)
    keep = (r.argsort(1).argsort(1) >= n_drop).float()
    mask = keep.view(B, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3).reshape(B, 64)
    return torch.cat([x * mask, mask], 1)

def full_view(x):
    return torch.cat([x, torch.ones_like(x)], 1)

class Encoder(nn.Module):
    def __init__(self, h=384):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, h), nn.GELU(), nn.Linear(h, h), nn.GELU(), nn.Linear(h, EMB_DIM))
    def forward(self, v): return self.net(v)

def set_lr(opt, base, frac):
    # short warm-up then cosine decay over the wall-clock budget
    lr = base * min(1.0, frac / 0.03) * (0.5 * (1 + np.cos(np.pi * min(frac, 1.0))) * 0.95 + 0.05)
    for g in opt.param_groups: g['lr'] = lr

def spectral_loss(u, v):
    # HaoChen et al. spectral contrastive loss: -2 E[u_i.v_i] + E_{i!=j}[(u_i.v_j)^2].
    # Minimiser = rows of the top eigenvectors of the normalised adjacency of the positive-pair graph.
    B = u.shape[0]
    pos = (u * v).sum(1).mean()
    G = u @ v.T
    off = (G.pow(2).sum() - G.diag().pow(2).sum()) / (B * (B - 1))
    return -2 * pos + off

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    t0 = time.time()
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder()
    pred = nn.Sequential(nn.Linear(EMB_DIM, 128), nn.GELU(), nn.Linear(128, EMB_DIM))
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X.astype(np.float32)); N = len(Xt); bank = shifted_bank(Xt)
    budget = time_budget_s * 0.82; steps = 0; nbr = None; KNN = 4
    while True:
        frac = (time.time() - t0) / budget
        if frac >= 1: break
        set_lr(opt, 1e-3, frac)
        if frac > 0.35 and steps % 50 == 0:
            # add data-manifold edges: mutual nearest neighbours in the current learned embedding
            with torch.no_grad():
                Z = F.normalize(enc(full_view(Xt)), dim=1)
                S = Z @ Z.T; S.fill_diagonal_(-2)
                top = S.topk(KNN, dim=1).indices
                mutual = (top[top] == torch.arange(N).view(N, 1, 1)).any(2)    # j in kNN(i) and i in kNN(j)
                nbr = torch.where(mutual, top, torch.arange(N).view(N, 1).expand(N, KNN))   # fall back to self
        idx = torch.randint(0, N, (256,), generator=gen)
        jdx = idx
        if nbr is not None:
            # with prob 0.3 the second view comes from a graph neighbour of the image
            alt = nbr[idx, torch.randint(0, KNN, (256,), generator=gen)]
            use = torch.rand(256, generator=gen) < 0.3
            jdx = torch.where(use, alt, idx)
        za = enc(make_view(bank, idx, gen, 4)); zb = enc(make_view(bank, jdx, gen, 6))
        zc = enc(full_view(Xt[idx]))
        # JEPA term: masked views predict the clean-image latent (stop-grad target) and each other
        loss_pred = F.mse_loss(pred(za), zc.detach()) + F.mse_loss(pred(zb), zc.detach()) \
                    + 0.5 * (F.mse_loss(pred(za), zb.detach()) + F.mse_loss(pred(zb), za.detach()))
        # spectral term on the augmentation(+neighbour) graph; scaled so a perfect fit has unit-ish norms
        loss_spec = spectral_loss(za / 2, zb / 2) + spectral_loss(za / 2, zc / 2)
        loss = loss_pred + 1.0 * loss_spec
        opt.zero_grad(); loss.backward(); opt.step(); steps += 1
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32))
            return enc(full_view(x)).numpy()
    return encode
