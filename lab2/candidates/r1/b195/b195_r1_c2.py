# IDEA: Borrow diffusion maps from spectral graph theory: besides predicting the latent of another masked view of the same image, the predictor also predicts the latent of a random pixel-space nearest neighbour (a different image), so the predictor acts as a diffusion operator on the data manifold and the encoder is pushed toward its slow, cluster-level eigenfunctions rather than per-image detail.
# TAGS: objective, data-use, views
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

def patch_mask(B, n_drop, gen):
    # (B,1,8,8) mask, 1 = visible; drops n_drop of the 16 2x2 patches per sample (vectorised)
    order = torch.rand(B, 16, generator=gen).argsort(1)
    keep = torch.ones(B, 16); keep.scatter_(1, order[:, :n_drop], 0.0)
    return keep.view(B, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3)

def shift_each(img, gen):
    # img: (B,C,8,8); independent shift of up to 1 pixel per sample, zero fill
    B = img.shape[0]
    p = F.pad(img, (1, 1, 1, 1))
    s = torch.randint(0, 9, (B,), generator=gen)
    out = torch.empty_like(img)
    for k in range(9):
        m = s == k
        if m.any():
            dy, dx = divmod(k, 3)
            out[m] = p[m][:, :, dy:dy + 8, dx:dx + 8]
    return out

def make_view(x, gen, n_drop=4):
    B = x.shape[0]
    img = shift_each(x.view(B, 1, 8, 8), gen)
    mask = patch_mask(B, n_drop, gen)
    return torch.cat([(img * mask).reshape(B, 64), mask.reshape(B, 64)], 1)

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
    def forward(self, v): return self.net(v)

def knn_graph(Xt, k=5):
    # pairing only (which images count as neighbouring views); never used as a feature
    Xn = F.normalize(Xt - Xt.mean(1, keepdim=True), dim=1)
    S = Xn @ Xn.T; S.fill_diagonal_(-2.0)
    return S.topk(k, dim=1).indices                           # (N, k)

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); pred = nn.Sequential(nn.Linear(EMB_DIM, 64), nn.GELU(), nn.Linear(64, EMB_DIM))
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X).float(); lam = 0.05; t0 = time.time(); B = 256; K = 5
    nbr = knn_graph(Xt, K); train_s = time_budget_s * 0.82
    while True:
        frac = (time.time() - t0) / train_s
        if frac >= 1: break
        for g in opt.param_groups: g['lr'] = 1e-3 * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * frac)))
        idx = torch.randint(0, len(Xt), (B,), generator=gen)
        jdx = nbr[idx, torch.randint(0, K, (B,), generator=gen)]   # one diffusion step on the kNN graph
        za, zb, zn = enc(make_view(Xt[idx], gen)), enc(make_view(Xt[idx], gen)), enc(make_view(Xt[jdx], gen))
        loss_same = F.mse_loss(pred(za), zb) + F.mse_loss(pred(zb), za)
        loss_nbr = F.mse_loss(pred(za), zn) + F.mse_loss(pred(zn), za)
        loss_pred = 0.5 * loss_same + 0.5 * loss_nbr
        loss = (1 - lam) * loss_pred + lam * (sigreg(za) + sigreg(zb) + sigreg(zn)) / 3
        opt.zero_grad(); loss.backward(); opt.step()
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32))
            return enc(torch.cat([x, torch.ones_like(x)], 1)).numpy()
    return encode
