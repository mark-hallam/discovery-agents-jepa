# IDEA: Coarse-to-fine latent prediction (borrowed from multigrid solvers / scale-space): besides masked+shifted contexts, the context is a low-resolution version of the image (2x2 average-pooled, or blurred, then shifted), and the predictor must recover the latent of the clean full-resolution image. Predicting fine from coarse selects for latents carried by low-frequency global shape, which is what PCA's top components and digit identity depend on, rather than for local stroke detail that survives patch masking.
# TAGS: views, objective, predictor, masking
import time, copy, numpy as np, torch, torch.nn as nn, torch.nn.functional as F

EMB_DIM = 16

def moment_reg(z):
    # first two moments only (zero mean, unit std hinge, decorrelated): leaves multi-modal cluster structure free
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

class EMAWeights:
    # Polyak averaging of encoder weights (stochastic-approximation tool): the probed encoder is the
    # time-average of the trajectory, which removes the last-step SGD noise from the frozen features.
    def __init__(self, enc, decay=0.99):
        self.m = copy.deepcopy(enc); self.decay = decay
        for p in self.m.parameters(): p.requires_grad_(False)
    @torch.no_grad()
    def update(self, enc, d=None):
        d = self.decay if d is None else d
        for pm, p in zip(self.m.parameters(), enc.parameters()): pm.mul_(d).add_(p, alpha=1 - d)

def make_encode(enc):
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(np.asarray(Xnp, dtype=np.float32))
            return enc(clean_view(x)).numpy()
    return encode

def coarse_view(x, gen):
    # per-sample: 2x2 average pool + nearest upsample, or 3x3 blur; then a random 1-px shift. No mask (all ones).
    B = x.shape[0]
    img = x.view(B, 1, 8, 8)
    pooled = F.avg_pool2d(img, 2).repeat_interleave(2, 2).repeat_interleave(2, 3)
    k = torch.tensor([1., 2., 1.]); k = (k[:, None] * k[None, :]); k = (k / k.sum()).view(1, 1, 3, 3)
    blurred = F.conv2d(F.pad(img, (1, 1, 1, 1)), k)
    pick = (torch.rand(B, 1, 1, 1, generator=gen) < 0.5).float()
    img = pick * pooled + (1 - pick) * blurred
    img = F.pad(img, (1, 1, 1, 1))
    crops = F.unfold(img, 8).transpose(1, 2)
    idx = torch.randint(0, 9, (B,), generator=gen)
    out = crops[torch.arange(B), idx]
    return clean_view(out), pick.view(B, 1)

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    t0 = time.time()
    enc = Encoder()
    # predictor told the view type (masked / pooled / blurred) and, for masked views, which patches were hidden
    pred = nn.Sequential(nn.Linear(EMB_DIM + 16 + 2, 128), nn.GELU(), nn.Linear(128, EMB_DIM))
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(np.asarray(X, dtype=np.float32)); N = len(Xt); w_reg = 1.0
    steps = 0
    while True:
        el = time.time() - t0
        if el + 3 * el / max(steps, 1) > time_budget_s * 0.8: break
        steps += 1
        b = Xt[torch.randint(0, N, (256,), generator=gen)]
        n_drop = int(torch.randint(2, 7, (1,), generator=gen))
        va, keep = make_view(b, gen, n_drop)
        vc, pick = coarse_view(b, gen)
        zt = enc(clean_view(b)); za = enc(va); zc = enc(vc)
        B = b.shape[0]
        ta = torch.cat([torch.zeros(B, 2)], 1)
        tc = torch.cat([pick, 1 - pick], 1)
        loss_m = F.mse_loss(pred(torch.cat([za, 1 - keep, ta], 1)), zt)
        loss_c = F.mse_loss(pred(torch.cat([zc, torch.zeros(B, 16), tc], 1)), zt)
        loss = loss_m + loss_c + w_reg * (moment_reg(zt) + moment_reg(za) + moment_reg(zc)) / 3 * 2
        opt.zero_grad(); loss.backward(); opt.step()
    return make_encode(enc)
