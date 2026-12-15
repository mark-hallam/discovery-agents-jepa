# IDEA: Recombination prediction (borrowed from genetics: crossover): a child image takes some 2x2 patches from parent x1 and the rest from x2 (single-point row/column splits or random patch sets), and the predictor must predict the child's latent from both parents' latents plus the crossover map. Masking is the special case of crossing with a blank parent; this forces a part-compositional latent (which parent's strokes are where) on top of the clean-target JEPA, with a moment-only regulariser.
# TAGS: objective, predictor, views, data-use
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

def crossover(x1, x2, gen):
    # returns child (B,64) and which-parent map g (B,16): 1 = patch from x1
    B = x1.shape[0]
    r = torch.arange(4).view(1, 4, 1).expand(B, 4, 4); c = torch.arange(4).view(1, 1, 4).expand(B, 4, 4)
    cut = torch.randint(1, 4, (B, 1, 1), generator=gen)
    kind = torch.randint(0, 3, (B, 1, 1), generator=gen)
    flip = torch.randint(0, 2, (B, 1, 1), generator=gen).bool()
    g_row = (r < cut); g_col = (c < cut)
    g_rand = (torch.rand(B, 4, 4, generator=gen) < 0.5)
    g = torch.where(kind == 0, g_row, torch.where(kind == 1, g_col, g_rand))
    g = torch.where(flip, ~g, g).float().reshape(B, 16)
    m = g.view(B, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3).reshape(B, 64)
    return m * x1 + (1 - m) * x2, g

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    t0 = time.time()
    enc = Encoder()
    pred = nn.Sequential(nn.Linear(EMB_DIM + 16, 128), nn.GELU(), nn.Linear(128, EMB_DIM))       # masked context -> clean
    xpred = nn.Sequential(nn.Linear(2 * EMB_DIM + 16, 128), nn.GELU(), nn.Linear(128, EMB_DIM))  # parents + map -> child
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()) + list(xpred.parameters()), lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(np.asarray(X, dtype=np.float32)); N = len(Xt); mu = 0.5; w_reg = 1.0
    steps = 0
    while True:
        el = time.time() - t0
        if el + 3 * el / max(steps, 1) > time_budget_s * 0.8: break
        steps += 1
        b = Xt[torch.randint(0, N, (256,), generator=gen)]
        b2 = Xt[torch.randint(0, N, (256,), generator=gen)]
        n_drop = int(torch.randint(2, 7, (1,), generator=gen))
        va, keep = make_view(b, gen, n_drop)
        za = enc(va); z1 = enc(clean_view(b)); z2 = enc(clean_view(b2))
        loss_pred = F.mse_loss(pred(torch.cat([za, 1 - keep], 1)), z1)
        child, g = crossover(b, b2, gen)
        zc = enc(clean_view(child))
        loss_x = F.mse_loss(xpred(torch.cat([z1, z2, g], 1)), zc)
        loss = loss_pred + mu * loss_x + w_reg * (moment_reg(z1) + moment_reg(za) + moment_reg(zc)) / 3 * 2
        opt.zero_grad(); loss.backward(); opt.step()
    return make_encode(enc)
