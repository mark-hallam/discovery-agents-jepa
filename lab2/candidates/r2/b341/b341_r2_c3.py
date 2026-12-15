# IDEA: Questions the assumption that a context view's prediction target is the latent of its OWN image: after a 35% warm-up with the clean-image target, the target becomes a blend of the image's clean embedding and the stop-gradient mean clean embedding of its 5 latent nearest neighbours (bank of all 1,300 clean embeddings, refreshed every 25 steps), so prediction pulls same-class images into tight clusters that a 10-shot probe can separate.
# TAGS: objective, data-use, views
import time, math, numpy as np, torch, torch.nn as nn, torch.nn.functional as F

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

def shift_imgs(x, gen, max_shift=1):
    # per-sample random shift by up to max_shift pixels (vectorised). Returns (B,8,8) and (B,2) offsets in [-1,1].
    B = x.shape[0]; m = max_shift
    img = F.pad(x.view(B, 8, 8), (m, m, m, m))
    d = torch.randint(0, 2 * m + 1, (B, 2), generator=gen)
    ar = torch.arange(8)
    rows = (d[:, 1:2] + ar).view(B, 8, 1).expand(B, 8, 8)
    cols = (d[:, 0:1] + ar).view(B, 1, 8).expand(B, 8, 8)
    out = img[torch.arange(B).view(B, 1, 1), rows, cols]
    return out, (d.float() - m) / max(m, 1)

def patch_keep(B, n_drop, gen):
    # (B,16) 0/1 keep map with n_drop (int or (B,) tensor) of the 16 2x2 patches dropped
    rank = torch.rand(B, 16, generator=gen).argsort(1).argsort(1)
    if not torch.is_tensor(n_drop): n_drop = torch.full((B,), n_drop)
    return (rank >= n_drop.view(B, 1)).float()

def up(keep):
    B = keep.shape[0]
    return keep.view(B, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3).reshape(B, 64)

def pack(img, mask):
    return torch.cat([img.reshape(-1, 64) * mask, mask], 1)

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
    def forward(self, v): return self.net(v)

def make_encode(enc):
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32))
            v = torch.cat([x, torch.ones_like(x)], 1)
            return enc(v).numpy()
    return encode

def set_lr(opt, frac, base=1e-3):
    lr = base * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(frac, 1.0))))
    for g in opt.param_groups: g['lr'] = lr

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    t0 = time.time()
    torch.set_num_threads(1)
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); pred = nn.Sequential(nn.Linear(EMB_DIM, 64), nn.GELU(), nn.Linear(64, EMB_DIM))
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X); lam = 0.05; B = 256; lim = time_budget_s * 0.85
    ones = torch.ones(B, 64)
    Xall = pack(Xt, torch.ones(len(Xt), 64)); bank = None; nn_idx = None; step = 0
    K = 5; warm = 0.35; alpha = 0.5
    maxdt = 0.0
    while True:
        el = time.time() - t0
        if el + 2 * maxdt >= lim: break
        ts = time.time()
        frac = el / lim
        set_lr(opt, frac)
        if frac >= warm and (bank is None or step % 25 == 0):
            with torch.no_grad():
                bank = enc(Xall)
                bn = F.normalize(bank - bank.mean(0), dim=1)
                sim = bn @ bn.T; sim.fill_diagonal_(-2)
                nn_idx = sim.topk(K, dim=1).indices
        ib = torch.randint(0, len(Xt), (B,), generator=gen)
        b = Xt[ib]
        # target: clean, unshifted, unmasked image = the probe-time input distribution
        zc = enc(pack(b, ones))
        if nn_idx is not None:
            nbr = bank[nn_idx[ib]].mean(1)
            tgt = (1 - alpha) * zc + alpha * nbr
        else:
            tgt = zc
        ctx = []
        for _ in range(2):
            img, _d = shift_imgs(b, gen)
            nd = torch.randint(3, 9, (B,), generator=gen)
            ctx.append(enc(pack(img, up(patch_keep(B, nd, gen)))))
        loss_pred = sum(F.mse_loss(pred(z), tgt) for z in ctx) / 2
        loss = (1 - lam) * loss_pred + lam * (sigreg(zc) + 0.5 * (sigreg(ctx[0]) + sigreg(ctx[1]))) / 2
        opt.zero_grad(); loss.backward(); opt.step(); step += 1
        maxdt = max(maxdt, time.time() - ts) if el > 0.05 * lim else maxdt
    return make_encode(enc)
