# IDEA: Law: JEPA prediction loss under a whitening constraint is CCA between view and target; per output dim it pays residual_i/var_i, so it either spends dims on predictable but tiny-variance pixel directions (linear solve here: CCA-16 keeps only 30% of PCA-16 variance; why whitened/linear JEPAs scored 0.28/0.54) or, under a soft constraint, collapses low-predictability dims (baseline spectrum ~rank 8). Derived fix: hard moment (whitening) constraint against collapse PLUS an encoder gain penalty gamma*||dz/dx||_F^2 that prices tiny-variance directions at gamma/var_i, with gamma=0.01=0.15*lambda_16 chosen so the linear optimum keeps ~90% of PCA-16 variance while bending toward view-predictable directions; clean-image target as in the 0.852 archive candidate.
# TAGS: regularizer, objective, target-encoder
import time, numpy as np, torch, torch.nn as nn, torch.nn.functional as F

EMB_DIM = 16
GAMMA = 0.01   # = 0.15 * lambda_16 of the pixel covariance (lambda_16 ~ 0.066); linear optimum keeps ~90% of PCA-16 variance
EPS = 0.05     # finite-difference step for the Hutchinson estimate of ||J||_F^2

def make_view(x, gen, n_drop=4):
    # per-sample random shift (up to 1 px) and per-sample drop of n_drop of 16 2x2 patches
    B = x.shape[0]
    img = F.pad(x.view(B, 1, 8, 8), (1, 1, 1, 1))
    crops = F.unfold(img, 8).transpose(1, 2)            # (B, 9, 64)
    idx = torch.randint(0, 9, (B,), generator=gen)
    img = crops[torch.arange(B), idx]
    order = torch.rand(B, 16, generator=gen).argsort(1)
    keep = torch.ones(B, 16); keep.scatter_(1, order[:, :n_drop], 0.)
    mask = keep.view(B, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3).reshape(B, 64)
    return torch.cat([img * mask, mask], 1), keep

def clean_view(x):
    return torch.cat([x, torch.ones_like(x)], 1)

def moment_reg(z):
    # whitening constraint on first two moments: unit std per dim (hinge), zero off-diagonal covariance, zero mean
    zc = z - z.mean(0)
    std = torch.sqrt(zc.var(0) + 1e-4)
    var_l = F.relu(1.0 - std).mean()
    C = (zc.T @ zc) / (z.shape[0] - 1)
    off = C - torch.diag(torch.diag(C))
    cov_l = (off ** 2).sum() / z.shape[1]
    return var_l + cov_l + (z.mean(0) ** 2).mean()

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
    def forward(self, v): return self.net(v)

def train(X, seed, time_budget_s):
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder()
    pred = nn.Sequential(nn.Linear(EMB_DIM + 16, 128), nn.GELU(), nn.Linear(128, EMB_DIM))  # conditioned on hidden-patch map
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X.astype(np.float32)); t0 = time.time(); steps = 0
    while True:
        el = time.time() - t0
        if el + 3 * el / max(steps, 1) > time_budget_s * 0.8: break
        steps += 1
        b = Xt[torch.randint(0, len(Xt), (256,), generator=gen)]
        n_drop = int(torch.randint(2, 7, (1,), generator=gen))
        va, keep = make_view(b, gen, n_drop)
        za = enc(va); zc = enc(clean_view(b))
        loss_pred = F.mse_loss(pred(torch.cat([za, 1 - keep], 1)), zc)
        # gain penalty: E||J u||^2 = ||J||_F^2 for u~N(0,I); MSE is a per-dim mean, so divide by EMB_DIM
        u = torch.randn(b.shape, generator=gen)
        gain = ((enc(clean_view(b + EPS * u)) - zc) / EPS).pow(2).sum(1).mean() / EMB_DIM
        loss = loss_pred + GAMMA * gain + moment_reg(zc) + moment_reg(za)
        opt.zero_grad(); loss.backward(); opt.step()
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32))
            return enc(clean_view(x)).numpy()
    return encode
