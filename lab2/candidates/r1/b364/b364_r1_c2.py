# IDEA: Predict a neighbour's latent, not only your own. After a warm-up, the predictor from view A must also predict the latent of the batch nearest neighbour (in latent space) of view B, a label-propagation idea from graph semi-supervised learning: it pulls same-digit images together, which is what a 10-shot probe needs and what pure view-invariance never asks for.
# TAGS: objective, data-use
import time, numpy as np, torch, torch.nn as nn, torch.nn.functional as F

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

_AR = torch.arange(8)

def make_view(x, gen, n_drop=4):
    # Vectorised: per-sample shift by up to 1 pixel, then drop n_drop of 16 2x2 patches.
    B = x.shape[0]
    img = F.pad(x.view(B, 8, 8), (1, 1, 1, 1))
    dx = torch.randint(0, 3, (B,), generator=gen); dy = torch.randint(0, 3, (B,), generator=gen)
    rows = (dy[:, None] + _AR)[:, :, None]; cols = (dx[:, None] + _AR)[:, None, :]
    img = img[torch.arange(B)[:, None, None], rows, cols]
    if n_drop > 0:
        r = torch.rand(B, 16, generator=gen)
        keep = (r > r.kthvalue(n_drop, dim=1).values[:, None]).float()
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

def nn_index(z):
    # index of the nearest other sample in the batch (cosine), no gradient
    with torch.no_grad():
        zn = F.normalize(z - z.mean(0), dim=1)
        s = zn @ zn.t(); s.fill_diagonal_(-2.0)
        return s.argmax(1)

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); pred = nn.Sequential(nn.Linear(EMB_DIM, 64), nn.GELU(), nn.Linear(64, EMB_DIM))
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X); lam = 0.05; t0 = time.time(); steps = 0; limit = time_budget_s * 0.8
    while time.time() - t0 < limit and steps < 4000:
        frac = min((time.time() - t0) / limit, 1.0)
        alpha = 0.5 * min(max((frac - 0.25) / 0.25, 0.0), 1.0)   # neighbour weight: 0 until 25%, ramps to 0.5 by 50%
        b = Xt[torch.randint(0, len(Xt), (384,), generator=gen)]
        za, zb = enc(make_view(b, gen)), enc(make_view(b, gen))
        pa, pb = pred(za), pred(zb)
        loss_pred = F.mse_loss(pa, zb) + F.mse_loss(pb, za)
        if alpha > 0:
            ia, ib = nn_index(za), nn_index(zb)
            loss_nn = F.mse_loss(pa, zb[ib].detach()) + F.mse_loss(pb, za[ia].detach())
            loss_pred = (1 - alpha) * loss_pred + alpha * loss_nn
        loss = (1 - lam) * loss_pred + lam * (sigreg(za) + sigreg(zb)) / 2
        opt.zero_grad(); loss.backward(); opt.step(); steps += 1
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32))
            v = torch.cat([x, torch.ones_like(x)], 1)
            return enc(v).numpy()
    return encode
