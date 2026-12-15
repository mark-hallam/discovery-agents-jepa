# IDEA: Stack the three round-1 gains that act on independent parts of the method: clean-image target with a mask-aware predictor (removes train/test input mismatch), superposition prediction z(a*x1+(1-a)*x2) from (z1,z2,a) (keeps the embedding near-linear along the data manifold, PCA-like), and moments-only regularisation instead of SIGReg (stops penalising the multi-modal class clusters a 10-shot probe needs).
# TAGS: objective, regularizer, views, predictor, data-use
import time, numpy as np, torch, torch.nn as nn, torch.nn.functional as F

EMB_DIM = 16

def sigreg(z, n_dirs=64, n_t=17):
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

def moment_reg(z):
    # first two moments only: zero mean, unit std (hinge), decorrelated
    zc = z - z.mean(0)
    std = torch.sqrt(zc.var(0) + 1e-4)
    var_l = F.relu(1.0 - std).mean()
    C = (zc.T @ zc) / (z.shape[0] - 1)
    off = C - torch.diag(torch.diag(C))
    return var_l + (off ** 2).sum() / z.shape[1] + (z.mean(0) ** 2).mean()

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

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
    def forward(self, v): return self.net(v)

class MixPred(nn.Module):
    # predicts z(a*x1+(1-a)*x2) from z1, z2, a: linear interpolation plus a small learned correction
    def __init__(self):
        super().__init__()
        self.corr = nn.Sequential(nn.Linear(2 * EMB_DIM + 1, 64), nn.GELU(), nn.Linear(64, EMB_DIM))
        nn.init.zeros_(self.corr[-1].weight); nn.init.zeros_(self.corr[-1].bias)
    def forward(self, z1, z2, a):
        return a * z1 + (1 - a) * z2 + 0.1 * self.corr(torch.cat([z1, z2, a], 1))

def train(X, seed, time_budget_s):
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); mp = MixPred()
    pred = nn.Sequential(nn.Linear(EMB_DIM + 16, 128), nn.GELU(), nn.Linear(128, EMB_DIM))  # conditioned on hidden-patch map
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()) + list(mp.parameters()), lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(np.asarray(X, dtype=np.float32)); N = len(Xt); mu = 0.5
    t0 = time.time(); steps = 0
    while True:
        el = time.time() - t0
        if el + 3 * el / max(steps, 1) > time_budget_s * 0.8: break
        steps += 1
        b = Xt[torch.randint(0, N, (256,), generator=gen)]
        b2 = Xt[torch.randint(0, N, (256,), generator=gen)]
        n_drop = int(torch.randint(2, 7, (1,), generator=gen))
        va, keep = make_view(b, gen, n_drop)
        a = torch.rand(256, 1, generator=gen) * 0.6 + 0.2
        # one batched encoder pass: context, clean b, clean b2, clean mixture
        Z = enc(torch.cat([va, clean_view(b), clean_view(b2), clean_view(a * b + (1 - a) * b2)], 0))
        za, zc, z2, zm = Z.split(256, 0)
        loss_pred = F.mse_loss(pred(torch.cat([za, 1 - keep], 1)), zc)
        loss_mix = F.mse_loss(mp(zc, z2, a), zm)
        loss = loss_pred + mu * loss_mix + moment_reg(zc) + 0.5 * moment_reg(za)
        opt.zero_grad(); loss.backward(); opt.step()
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32))
            return enc(clean_view(x)).numpy()
    return encode
