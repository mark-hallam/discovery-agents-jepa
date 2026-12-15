# IDEA: Diffusion-map targets (borrowed from spectral graph methods): three masked views predict an EMA-teacher clean embedding that has been smoothed by a TWO-step random walk on a MUTUAL-kNN graph of all 1,300 teacher embeddings, with the smoothing weight annealed up. Mutual edges cut cross-class links, two steps reach the whole local cluster, so the latent contracts onto class modes, which is what a 10-label probe needs.
# TAGS: target-encoder, objective, data-use, views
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

def patch_mask(img, gen, max_drop):
    # img (B,8,8): drop 0..max_drop of the 16 2x2 patches per sample; return (B,128) = [masked pixels, mask]
    B = img.shape[0]
    rank = torch.rand(B, 16, generator=gen).argsort(1).argsort(1)
    n_drop = torch.randint(0, max_drop + 1, (B, 1), generator=gen)
    keep = (rank >= n_drop).float()
    mask = keep.view(B, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3).view(B, 8, 8)
    return torch.cat([(img * mask).reshape(B, 64), mask.reshape(B, 64)], 1)

def make_view(x, gen, max_drop=6):
    # per-sample shift by up to 1 pixel, then patch masking (vectorised)
    B = x.shape[0]
    pad = F.pad(x.view(B, 8, 8), (1, 1, 1, 1))
    dy = torch.randint(0, 3, (B,), generator=gen); dx = torch.randint(0, 3, (B,), generator=gen)
    ar = torch.arange(8)
    ys = (dy[:, None] + ar)[:, :, None]; xs = (dx[:, None] + ar)[:, None, :]
    img = pad[torch.arange(B)[:, None, None], ys, xs]
    return patch_mask(img, gen, max_drop)

def clean_view(x):
    return torch.cat([x, torch.ones_like(x)], 1)

def set_lr(opt, frac, base=2e-3, warm=0.03):
    lr = base * frac / warm if frac < warm else base * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(1.0, (frac - warm) / (1 - warm)))))
    for g in opt.param_groups: g['lr'] = lr

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
    def forward(self, v): return self.net(v)

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); pred = nn.Sequential(nn.Linear(EMB_DIM, 64), nn.GELU(), nn.Linear(64, EMB_DIM))
    tgt = copy.deepcopy(enc)
    for p in tgt.parameters(): p.requires_grad_(False)
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=2e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X.astype(np.float32)); N = len(Xt); Xc = clean_view(Xt)
    lam = 0.05; t0 = time.time(); T = time_budget_s * 0.85; step = 0; K = min(8, N); V = 3; B = 192
    bank = None; smooth = None
    while True:
        frac = (time.time() - t0) / T
        if frac >= 1: break
        set_lr(opt, frac)
        if step % 25 == 0:
            with torch.no_grad():
                bank = tgt(Xc)                                   # EMA-teacher embeddings of all clean images
                if frac > 0.15:
                    zs = (bank - bank.mean(0)) / (bank.std(0) + 1e-6)
                    nn_idx = torch.cdist(zs, zs).topk(K, largest=False).indices
                    A = torch.zeros(N, N); A.scatter_(1, nn_idx, 1.0)
                    A = A * A.t(); A.fill_diagonal_(1.0)          # mutual kNN + self loop
                    P = A / A.sum(1, keepdim=True)
                    smooth = P @ (P @ bank)                       # two-step random walk = diffusion-map smoothing
        idx = torch.randint(0, N, (B,), generator=gen); b = Xt[idx]
        with torch.no_grad():
            if smooth is None: target = bank[idx]
            else:
                a = 0.7 * min(1.0, (frac - 0.15) / 0.5)           # anneal toward the diffused target
                target = (1 - a) * bank[idx] + a * smooth[idx]
        zs_ = [enc(make_view(b, gen)) for _ in range(V)]
        loss_pred = sum(F.mse_loss(pred(z), target) for z in zs_) / V
        loss_x = sum(F.mse_loss(pred(zs_[i]), zs_[(i + 1) % V].detach()) for i in range(V)) / V
        loss = (1 - lam) * (loss_pred + 0.5 * loss_x) + lam * sum(sigreg(z) for z in zs_) / V
        opt.zero_grad(); loss.backward(); opt.step(); step += 1
        with torch.no_grad():
            for pt, po in zip(tgt.parameters(), enc.parameters()): pt.mul_(0.98).add_(po, alpha=0.02)
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            return enc(clean_view(torch.from_numpy(Xnp.astype(np.float32)))).numpy()
    return encode
