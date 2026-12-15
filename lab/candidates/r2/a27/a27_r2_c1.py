# IDEA: Combine the three strongest round-1 levers into one objective: (a) only first/second-moment anti-collapse (variance hinge + decorrelation) instead of SIGReg, so cluster-shaped marginals are not penalised; (b) asymmetric target = latent of the clean image that encode() actually sees, with a mask-aware predictor; (c) superposition prediction of the latent of a pixel mixture, which keeps the encoder near-linear along chords and so preserves PCA-like global geometry.
# TAGS: objective, regularizer, views, predictor, target-encoder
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

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
    def forward(self, v): return self.net(v)

class MaskPred(nn.Module):
    # predicts the clean-image latent from a masked view's latent, told which patches were hidden
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(EMB_DIM + 16, 128), nn.GELU(), nn.Linear(128, EMB_DIM))
    def forward(self, z, keep): return self.net(torch.cat([z, 1 - keep], 1))

class MixPred(nn.Module):
    # z(a*x1+(1-a)*x2) ~= a*z1+(1-a)*z2 + small learned correction
    def __init__(self):
        super().__init__()
        self.corr = nn.Sequential(nn.Linear(2 * EMB_DIM + 1, 64), nn.GELU(), nn.Linear(64, EMB_DIM))
        nn.init.zeros_(self.corr[-1].weight); nn.init.zeros_(self.corr[-1].bias)
    def forward(self, z1, z2, a):
        return a * z1 + (1 - a) * z2 + 0.1 * self.corr(torch.cat([z1, z2, a], 1))

def moment_reg(z):
    zc = z - z.mean(0)
    std = torch.sqrt(zc.var(0) + 1e-4)
    var_l = F.relu(1.0 - std).mean()
    C = (zc.T @ zc) / (z.shape[0] - 1)
    off = C - torch.diag(torch.diag(C))
    return var_l + (off ** 2).sum() / z.shape[1] + (z.mean(0) ** 2).mean()

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    t0 = time.time()
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); pv = nn.Sequential(nn.Linear(EMB_DIM, 64), nn.GELU(), nn.Linear(64, EMB_DIM))
    pm = MaskPred(); mp = MixPred()
    params = list(enc.parameters()) + list(pv.parameters()) + list(pm.parameters()) + list(mp.parameters())
    opt = torch.optim.AdamW(params, lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(np.asarray(X, dtype=np.float32)); N = len(Xt); steps = 0
    while True:
        el = time.time() - t0
        if el + 3 * el / max(steps, 1) > time_budget_s * 0.8: break
        steps += 1
        b = Xt[torch.randint(0, N, (256,), generator=gen)]
        b2 = Xt[torch.randint(0, N, (256,), generator=gen)]
        n_drop = int(torch.randint(2, 7, (1,), generator=gen))
        va, ka = make_view(b, gen, n_drop); vb, kb = make_view(b, gen, n_drop)
        a = torch.rand(256, 1, generator=gen) * 0.6 + 0.2
        za, zb = enc(va), enc(vb)
        zc, z2, zm = enc(clean_view(b)), enc(clean_view(b2)), enc(clean_view(a * b + (1 - a) * b2))
        l_view = F.mse_loss(pv(za), zb) + F.mse_loss(pv(zb), za)
        l_clean = F.mse_loss(pm(za, ka), zc) + F.mse_loss(pm(zb, kb), zc)
        l_mix = F.mse_loss(mp(zc, z2, a), zm)
        l_reg = moment_reg(zc) + moment_reg(za) + moment_reg(zb)
        loss = 0.5 * l_view + l_clean + 0.5 * l_mix + l_reg
        opt.zero_grad(); loss.backward(); opt.step()
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            return enc(clean_view(torch.from_numpy(np.asarray(Xnp, dtype=np.float32)))).numpy()
    return encode
