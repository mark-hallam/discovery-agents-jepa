# IDEA: Question "the embedding must be invariant to the augmentations": invariance throws away position/stroke detail that PCA keeps. Borrow the action-conditioned forward model from robotics/world models: the predictor is told the context's shift+patch mask and the target's shift, and predicts the EMA embedding of the target's CLEAN shifted image, so the encoder may stay equivariant and keep information (an equivariant JEPA), with SIGReg on clean embeddings.
# TAGS: predictor, views, target-encoder, objective
import time, math, copy, numpy as np, torch, torch.nn as nn, torch.nn.functional as F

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

def all_shifts(x):
    # (B,64) -> (B,9,64): the 9 copies shifted by up to 1 pixel (zero padded); index 4 is unshifted
    B = x.shape[0]
    img = F.pad(x.view(B, 1, 8, 8), (1, 1, 1, 1))
    return img.unfold(2, 8, 1).unfold(3, 8, 1).reshape(B, 9, 64)

def rand_mask(B, gen, max_drop):
    rank = torch.rand(B, 16, generator=gen).argsort(1).argsort(1)
    n_drop = torch.randint(0, max_drop + 1, (B, 1), generator=gen)
    keep = (rank >= n_drop).float()
    return keep, keep.view(B, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3).reshape(B, 64)

def make_view(x, gen, max_drop=6):
    # per-sample random shift (0..8 index), then drop 0..max_drop of 16 2x2 patches
    B = x.shape[0]
    s = torch.randint(0, 9, (B,), generator=gen)
    img = all_shifts(x)[torch.arange(B), s]
    keep, mask = rand_mask(B, gen, max_drop)
    return torch.cat([img * mask, mask], 1), s, keep

def clean_view(x):
    return torch.cat([x, torch.ones_like(x)], 1)

def set_lr(opt, frac, base=2e-3, warm=0.03):
    lr = base * frac / warm if frac < warm else base * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(1.0, (frac - warm) / (1 - warm)))))
    for g in opt.param_groups: g['lr'] = lr

def ema(tgt, enc, m=0.98):
    with torch.no_grad():
        for pt, po in zip(tgt.parameters(), enc.parameters()): pt.mul_(m).add_(po, alpha=1 - m)

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
    def forward(self, v): return self.net(v)

class Predictor(nn.Module):
    # action-conditioned: z_ctx + (ctx shift one-hot 9, ctx patch keep 16) + (target shift one-hot 9)
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(EMB_DIM + 9 + 16 + 9, 128), nn.GELU(), nn.Linear(128, 128), nn.GELU(), nn.Linear(128, EMB_DIM))
    def forward(self, z, s_ctx, keep, s_tgt):
        return self.net(torch.cat([z, F.one_hot(s_ctx, 9).float(), keep, F.one_hot(s_tgt, 9).float()], 1))

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    torch.set_num_threads(1)
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); pred = Predictor()
    tgt = copy.deepcopy(enc)
    for p in tgt.parameters(): p.requires_grad_(False)
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=2e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X.astype(np.float32)); N = len(Xt)
    lam = 0.05; t0 = time.time(); T = time_budget_s * 0.82; B = 256
    while True:
        frac = (time.time() - t0) / T
        if frac >= 1: break
        set_lr(opt, frac)
        b = Xt[torch.randint(0, N, (B,), generator=gen)]
        sh = all_shifts(b)                                   # (B,9,64)
        loss_pred = 0.0
        zs = []
        for _ in range(2):
            v, s_ctx, keep = make_view(b, gen, max_drop=8)
            z = enc(v); zs.append(z)
            s_tgt = torch.randint(0, 9, (B,), generator=gen)
            with torch.no_grad():
                target = tgt(clean_view(sh[torch.arange(B), s_tgt]))
            loss_pred = loss_pred + F.mse_loss(pred(z, s_ctx, keep, s_tgt), target)
        zc = enc(clean_view(b))
        loss = (1 - lam) * loss_pred + lam * (sigreg(zc) + 0.25 * (sigreg(zs[0]) + sigreg(zs[1])))
        opt.zero_grad(); loss.backward(); opt.step()
        ema(tgt, enc, 0.98)
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            return enc(clean_view(torch.from_numpy(Xnp.astype(np.float32)))).numpy()
    return encode
