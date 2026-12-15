# IDEA: Replace the "embeddings must be a whitened/isotropic Gaussian" anti-collapse with an isometry principle from multidimensional scaling: clean-image latent distances must stay proportional to pixel distances (stress loss), so collapse is impossible and the variance spectrum stays PCA-like, while the JEPA loss (masked+shifted view predicts the clean latent) carves in occlusion/shift invariance on top.
# TAGS: regularizer, objective, views
import time, numpy as np, torch, torch.nn as nn, torch.nn.functional as F

EMB_DIM = 16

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
    # first two moments only: zero mean, unit std (hinge), decorrelated
    zc = z - z.mean(0)
    std = torch.sqrt(zc.var(0) + 1e-4)
    var_l = F.relu(1.0 - std).mean()
    C = (zc.T @ zc) / (z.shape[0] - 1)
    off = C - torch.diag(torch.diag(C))
    return var_l + (off ** 2).sum() / z.shape[1] + (z.mean(0) ** 2).mean()

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
    def forward(self, v): return self.net(v)

def stress(z, x, scale):
    # metric-MDS stress on all pairs in the batch: ||z_i - z_j|| ~ scale * ||x_i - x_j|| / mean pixel distance
    dz = torch.cdist(z, z); dx = torch.cdist(x, x)
    iu = torch.triu_indices(len(x), len(x), 1)
    dz, dx = dz[iu[0], iu[1]], dx[iu[0], iu[1]]
    tgt = scale * dx / dx.mean()
    return ((dz - tgt) ** 2).mean() / scale ** 2

def train(X, seed, time_budget_s):
    t0 = time.time()
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder()
    pred = nn.Sequential(nn.Linear(EMB_DIM + 16, 128), nn.GELU(), nn.Linear(128, EMB_DIM))  # told which patches are hidden
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(np.asarray(X, dtype=np.float32)); N = len(Xt)
    scale = float(np.sqrt(2 * EMB_DIM))  # typical distance between two N(0, I_16) points
    w_iso = 4.0; steps = 0
    while True:
        el = time.time() - t0
        if el + 3 * el / max(steps, 1) > time_budget_s * 0.8: break
        steps += 1
        b = Xt[torch.randint(0, N, (256,), generator=gen)]
        n_drop = int(torch.randint(2, 7, (1,), generator=gen))
        va, keep = make_view(b, gen, n_drop)
        za = enc(va); zc = enc(clean_view(b))
        loss_pred = F.mse_loss(pred(torch.cat([za, 1 - keep], 1)), zc)
        zcc = zc - zc.mean(0)
        loss = loss_pred + w_iso * stress(zcc, b, scale) + (zc.mean(0) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32))
            return enc(clean_view(x)).numpy()
    return encode
