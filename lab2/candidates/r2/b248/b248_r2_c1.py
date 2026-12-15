# IDEA: Assumption dropped: "an image's target is its own latent". Combine the two best round-1 ideas and sharpen them: masked/shifted contexts predict the CLEAN latent of the image AND the mean clean latent of its k=4 mutual-ish nearest neighbours (found in an EMA encoder's space, refreshed often), so prediction denoises towards class-level structure; the EMA (weight-averaged) encoder is returned.
# TAGS: data-use, objective, target-encoder, views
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

def shift(x, gen):
    # per-sample random shift by up to 1 pixel (vectorised)
    B = x.shape[0]
    img = F.pad(x.view(B, 1, 8, 8), (1, 1, 1, 1))
    patches = F.unfold(img, 8)                                  # (B, 64, 9)
    idx = torch.randint(0, 9, (B,), generator=gen)
    return patches[torch.arange(B), :, idx]                     # (B, 64)

def up(keep):
    B = keep.shape[0]
    return keep.view(B, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3).reshape(B, 64)

def rand_keep(B, n_drop, gen):
    # (B,16) 0/1 keep map with exactly n_drop zeros per row (vectorised)
    rank = torch.rand(B, 16, generator=gen).argsort(1).argsort(1)
    return (rank >= n_drop).float()

def pack(img, mask):
    return torch.cat([img * mask, mask], 1)

def clean(x):
    return torch.cat([x, torch.ones_like(x)], 1)

def make_encode(enc):
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32))
            return enc(clean(x)).numpy()
    return encode

def set_lr(opt, frac, base=1e-3):
    # cosine decay driven by elapsed fraction of the time budget
    lr = base * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(frac, 1.0))))
    for g in opt.param_groups: g['lr'] = lr * g.get('lr_mult', 1.0)

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
    def forward(self, v): return self.net(v)

def knn(enc, Xt, k):
    # k nearest other images by cosine similarity of clean embeddings in the learned space (no labels)
    with torch.no_grad():
        z = enc(clean(Xt)); z = F.normalize(z - z.mean(0), dim=1)
        s = z @ z.T; s.fill_diagonal_(-2.0)
        return s.topk(k, dim=1).indices                           # (N, k)

def train(X, seed, time_budget_s):
    t0 = time.time()
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); ema = Encoder(); ema.load_state_dict(enc.state_dict())
    for p in ema.parameters(): p.requires_grad_(False)
    pred = nn.Sequential(nn.Linear(EMB_DIM, 64), nn.GELU(), nn.Linear(64, EMB_DIM))
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X); N = len(Xt); lam = 0.05; budget = time_budget_s * 0.75
    B = 256; K = 4; ones = torch.ones(B, 64)
    nbr = None; last = -1.0; warm = 0.25; steps = 0
    while True:
        frac = (time.time() - t0) / budget
        if frac >= 1: break
        set_lr(opt, frac)
        if frac >= warm and frac - last >= 0.04:
            nbr = knn(ema, Xt, K); last = frac
        idx = torch.randint(0, N, (B,), generator=gen); b = Xt[idx]
        zt = enc(pack(b, ones))                                    # clean latent: what encode() produces
        za = enc(pack(shift(b, gen), up(rand_keep(B, 6, gen))))
        zb = enc(pack(shift(b, gen), up(rand_keep(B, 6, gen))))
        pa, pb = pred(za), pred(zb)
        loss_pred = F.mse_loss(pa, zt) + F.mse_loss(pb, zt)
        if nbr is not None:
            # latent target = mean clean latent of the K neighbours (online encoder, so gradients
            # also pull neighbours together; SIGReg on clean latents prevents collapse)
            zn = enc(clean(Xt[nbr[idx]].reshape(B * K, 64))).view(B, K, EMB_DIM).mean(1)
            w = 0.6 * min(1.0, (frac - warm) / 0.15)               # ramp the neighbour term in
            loss_pred = loss_pred + w * (F.mse_loss(pa, zn) + F.mse_loss(pb, zn) + F.mse_loss(pred(zt), zn))
        loss = (1 - lam) * loss_pred + lam * (sigreg(zt) + 0.5 * (sigreg(za) + sigreg(zb))) / 2
        opt.zero_grad(); loss.backward(); opt.step(); steps += 1
        d = min(0.99, (1 + steps) / (10 + steps))
        with torch.no_grad():
            for pe, p in zip(ema.parameters(), enc.parameters()): pe.mul_(d).add_(p, alpha=1 - d)
    return make_encode(ema)
