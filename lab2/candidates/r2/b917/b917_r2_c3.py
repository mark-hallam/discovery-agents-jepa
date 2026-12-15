# IDEA: Assumption questioned: that the only thing a context should predict is the latent of its OWN image. With 10 labels per class, what matters is that same-digit images land together, which self-prediction never asks for. On top of the clean-target objective, after a warm-up each sample with a MUTUAL latent nearest neighbour (refreshed table over all 1,300 clean embeddings) also has a masked view of that neighbour predict this image's clean embedding, pulling likely same-class images together; mutuality filters wrong neighbours.
# TAGS: data-use, objective, views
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
    # per-sample random shift by up to max_shift pixels (vectorised). Returns (B,8,8).
    B = x.shape[0]; m = max_shift
    img = F.pad(x.view(B, 8, 8), (m, m, m, m))
    d = torch.randint(0, 2 * m + 1, (B, 2), generator=gen)
    ar = torch.arange(8)
    rows = (d[:, 1:2] + ar).view(B, 8, 1).expand(B, 8, 8)
    cols = (d[:, 0:1] + ar).view(B, 1, 8).expand(B, 8, 8)
    return img[torch.arange(B).view(B, 1, 1), rows, cols]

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

def set_lr(opt, frac, base=1e-3):
    lr = base * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(frac, 1.0))))
    for g in opt.param_groups: g['lr'] = lr

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
    def forward(self, v): return self.net(v)

def clean(x): return torch.cat([x, torch.ones_like(x)], 1)

def make_encode(enc):
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            return enc(clean(torch.from_numpy(Xnp.astype(np.float32)))).numpy()
    return encode

def mutual_nn(enc, Xt, K=5):
    # for each image: one mutual neighbour index (or -1) from cosine kNN on clean embeddings
    with torch.no_grad():
        z = F.normalize(enc(clean(Xt)), dim=1)
        s = z @ z.T; s.fill_diagonal_(-2.0)
        idx = s.topk(K, dim=1).indices                     # (N,K)
        N = len(Xt)
        A = torch.zeros(N, N, dtype=torch.bool); A[torch.arange(N).view(-1, 1), idx] = True
        M = A & A.T
        sm = torch.where(M, s, torch.full_like(s, -3.0))
        best = sm.argmax(1)
        has = M.any(1)
        return torch.where(has, best, torch.full_like(best, -1))

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    torch.set_num_threads(1)
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); pred = nn.Sequential(nn.Linear(EMB_DIM, 64), nn.GELU(), nn.Linear(64, EMB_DIM))
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X.astype(np.float32)); N = len(Xt)
    lam = 0.05; t0 = time.time(); B = 256; lim = time_budget_s * 0.85
    ones = torch.ones(B, 64); steps = 0; nbr = None; last = -10 ** 9; w_nn = 0.5
    while True:
        el = time.time() - t0
        if el >= lim: break
        frac = el / lim; set_lr(opt, frac)
        if frac > 0.3 and steps - last >= 40:
            enc.eval(); nbr = mutual_nn(enc, Xt); enc.train(); last = steps
        i = torch.randint(0, N, (B,), generator=gen); b = Xt[i]
        zc = enc(pack(b, ones))                           # target: clean image
        ctx = []
        for k in range(2):
            img = shift_imgs(b, gen)
            nd = torch.randint(3, 9, (B,), generator=gen)
            ctx.append(enc(pack(img, up(patch_keep(B, nd, gen)))))
        loss_pred = sum(F.mse_loss(pred(z), zc) for z in ctx) / 2
        sreg = sigreg(zc) + 0.5 * (sigreg(ctx[0]) + sigreg(ctx[1]))
        if nbr is not None:
            j = nbr[i]; ok = j >= 0
            if ok.sum() > 8:
                bj = Xt[j[ok]]; Bj = bj.shape[0]
                zn = enc(pack(shift_imgs(bj, gen), up(patch_keep(Bj, torch.randint(2, 7, (Bj,), generator=gen), gen))))
                ramp = min(1.0, (frac - 0.3) / 0.2)
                loss_pred = loss_pred + w_nn * ramp * F.mse_loss(pred(zn), zc[ok])
        loss = (1 - lam) * loss_pred + lam * sreg / 2
        opt.zero_grad(); loss.backward(); opt.step(); steps += 1
    return make_encode(enc)
