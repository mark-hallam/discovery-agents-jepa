# IDEA: One law: stationarity of [prediction error - coding rate] gives var_i = mu/(2(1-rho_i^2)) - eps^2, so variance goes to whatever the TARGET makes predictable. Same-image targets make writer/instance detail predictable; so targets are changed to (a) latent-space nearest neighbours (rho survives only for class-level features) and (b) the clean image (the probe's input), under the coding-rate regulariser instead of SIGReg, which would fight the resulting clusters.
# TAGS: objective, regularizer, views, data-use
import time, math, numpy as np, torch, torch.nn as nn, torch.nn.functional as F

EMB_DIM = 16
MU, EPS2 = 1.0, 0.25
_AR = torch.arange(8)

def shift_imgs(x, dx, dy):
    # x: (B,64); dx, dy: (B,) ints in {0,1,2} (1 = no shift)
    B = x.shape[0]
    img = F.pad(x.view(B, 8, 8), (1, 1, 1, 1))
    rows = (dy[:, None] + _AR)[:, :, None].expand(B, 8, 8)
    cols = (dx[:, None] + _AR)[:, None, :].expand(B, 8, 8)
    return img[torch.arange(B)[:, None, None], rows, cols]

def make_view(x, gen, lo=4, hi=4):
    # per-sample random shift by up to 1 pixel, then drop lo..hi of the 16 2x2 patches.
    # returns the encoder input (B,128) plus the nuisance variables (dx, dy, keep).
    B = x.shape[0]
    dx = torch.randint(0, 3, (B,), generator=gen); dy = torch.randint(0, 3, (B,), generator=gen)
    img = shift_imgs(x, dx, dy)
    rank = torch.rand(B, 16, generator=gen).argsort(1).argsort(1)
    nd = torch.randint(lo, hi + 1, (B, 1), generator=gen)
    keep = (rank >= nd).float()
    mask = keep.view(B, 4, 4).repeat_interleave(2, 1).repeat_interleave(2, 2)
    return torch.cat([(img * mask).reshape(B, 64), mask.reshape(B, 64)], 1), dx, dy, keep

def clean_view(x):
    return torch.cat([x, torch.ones_like(x)], 1)

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
    def forward(self, v): return self.net(v)

def set_lr(opt, frac, base=1e-3):
    lr = base * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(1.0, frac))))
    for g in opt.param_groups: g['lr'] = lr

def coding_rate(z):
    # rate-distortion coding rate of the batch: 1/2 logdet(I + Cov/eps^2). Replaces SIGReg (no shape constraint).
    zc = z - z.mean(0, keepdim=True)
    C = zc.T @ zc / z.shape[0]
    return 0.5 * torch.logdet(torch.eye(z.shape[1]) + C / EPS2)

def sqerr(p, t):
    # per-sample squared error summed over dims: sum_i var_i (1 - rho_i^2) at the optimum predictor
    return (p - t).pow(2).sum(1).mean()

def finish(enc):
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(np.asarray(Xnp).astype(np.float32))
            return enc(clean_view(x)).numpy()
    return encode

def step(opt, loss, params):
    if not torch.isfinite(loss): return False
    opt.zero_grad(); loss.backward()
    nn.utils.clip_grad_norm_(params, 5.0)
    opt.step(); return True

KNN = 4
W_KIN, W_CLEAN = 2.0 / 3.0, 1.0 / 3.0   # weights sum to 1, so the derived variance floor mu/2 - eps^2 = 0.25 is unchanged

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); pred = nn.Sequential(nn.Linear(EMB_DIM, 64), nn.GELU(), nn.Linear(64, EMB_DIM))
    params = list(enc.parameters()) + list(pred.parameters())
    opt = torch.optim.AdamW(params, lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X.astype(np.float32)); N = len(Xt); B = 256
    t0 = time.time(); T = time_budget_s * 0.8; steps = 0; nn_idx = None
    while True:
        el = time.time() - t0
        if el >= T: break
        frac = el / T; set_lr(opt, frac)
        if frac > 0.2 and (nn_idx is None or steps % 100 == 0):
            with torch.no_grad():   # neighbour table in the current latent space (centred cosine)
                Z = enc(clean_view(Xt)); Z = F.normalize(Z - Z.mean(0, keepdim=True), dim=1)
                S = Z @ Z.T; S.fill_diagonal_(-2.0)
                nn_idx = S.topk(KNN, dim=1).indices
        idx = torch.randint(0, N, (B,), generator=gen); tgt = idx
        if nn_idx is not None:
            p_kin = 0.5 * min(1.0, (frac - 0.2) / 0.2)
            pick = nn_idx[idx, torch.randint(0, KNN, (B,), generator=gen)]
            tgt = torch.where(torch.rand(B, generator=gen) < p_kin, pick, idx)
        b = Xt[idx]
        za = enc(make_view(b, gen, 2, 6)[0])
        zb = enc(make_view(Xt[tgt], gen, 0, 4)[0])     # view of self or of a latent neighbour
        zc = enc(clean_view(b))                        # the probe-time input
        pa = pred(za)
        loss = W_KIN * sqerr(pa, zb) + W_CLEAN * sqerr(pa, zc) \
               - MU * (coding_rate(za) + coding_rate(zb) + coding_rate(zc)) / 3
        if not step(opt, loss, params): break
        steps += 1
    return finish(enc)
