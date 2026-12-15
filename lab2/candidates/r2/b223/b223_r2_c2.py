# IDEA: Assumption questioned: the encoder must be INVARIANT to the augmentation. Borrow the action-conditioned world model from control: tell the predictor the relative shift and which patches the target sees, so pose is no longer "unpredictable". In var_i = mu/(2(1-rho_i^2)) - eps^2 pose-carrying features then keep rho near 1 and are retained (as in PCA, which keeps them and wins), while only content that a masked view truly cannot infer is squeezed to the floor.
# TAGS: predictor, objective, regularizer, views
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

COND = 10 + 16   # one-hot relative shift in x and y (5 each) + target patch-visibility map

def cond_vec(dxa, dya, dxb, dyb, keepb):
    return torch.cat([F.one_hot(dxb - dxa + 2, 5).float(), F.one_hot(dyb - dya + 2, 5).float(), keepb], 1)

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder()
    pred = nn.Sequential(nn.Linear(EMB_DIM + COND, 128), nn.GELU(), nn.Linear(128, EMB_DIM))
    params = list(enc.parameters()) + list(pred.parameters())
    opt = torch.optim.AdamW(params, lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X.astype(np.float32)); N = len(Xt); B = 256
    one = torch.ones(B, dtype=torch.long); full = torch.ones(B, 16)
    t0 = time.time(); T = time_budget_s * 0.82
    while True:
        el = time.time() - t0
        if el >= T: break
        set_lr(opt, el / T)
        b = Xt[torch.randint(0, N, (B,), generator=gen)]
        va, dxa, dya, ka = make_view(b, gen, 3, 7)
        vb, dxb, dyb, kb = make_view(b, gen, 3, 7)
        za, zb, zc = enc(va), enc(vb), enc(clean_view(b))
        # masked -> masked, both directions, each told the pose change and the target's visible patches
        l_ab = sqerr(pred(torch.cat([za, cond_vec(dxa, dya, dxb, dyb, kb)], 1)), zb)
        l_ba = sqerr(pred(torch.cat([zb, cond_vec(dxb, dyb, dxa, dya, ka)], 1)), za)
        # masked -> clean unshifted image (the probe's input): "action" = undo my shift, reveal everything
        l_ac = sqerr(pred(torch.cat([za, cond_vec(dxa, dya, one, one, full)], 1)), zc)
        loss = (l_ab + l_ba + l_ac) / 3 - MU * (coding_rate(za) + coding_rate(zb) + coding_rate(zc)) / 3
        if not step(opt, loss, params): break
    return finish(enc)
