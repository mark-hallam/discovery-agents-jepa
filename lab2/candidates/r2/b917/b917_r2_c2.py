# IDEA: Assumption questioned: that the encoder must be a purely nonlinear MLP trained from scratch, when the bar to beat is a LINEAR 16-d map. The encoder gets a learned linear pixel-to-embedding path added to the MLP output (so linear structure is easy to reach and the MLP only adds nonlinear corrections), trained with masked/shifted contexts predicting the CLEAN image's embedding; encode() uses an EMA of the encoder weights to cut few-shot noise from the last iterate.
# TAGS: architecture, objective, views, optimisation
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
        self.mlp = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
        self.lin = nn.Linear(64, EMB_DIM)            # learned linear path from (masked) pixels
        self.gate = nn.Parameter(torch.tensor(0.5))  # scale of the nonlinear correction
    def forward(self, v):
        return self.lin(v[:, :64]) + self.gate * self.mlp(v)

def make_encode(enc):
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32))
            return enc(torch.cat([x, torch.ones_like(x)], 1)).numpy()
    return encode

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    torch.set_num_threads(1)
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); pred = nn.Sequential(nn.Linear(EMB_DIM, 64), nn.GELU(), nn.Linear(64, EMB_DIM))
    ema = Encoder(); ema.load_state_dict(enc.state_dict())
    for p in ema.parameters(): p.requires_grad_(False)
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X.astype(np.float32)); lam = 0.05; t0 = time.time(); B = 256; lim = time_budget_s * 0.85
    ones = torch.ones(B, 64); steps = 0
    while True:
        el = time.time() - t0
        if el >= lim: break
        frac = el / lim; set_lr(opt, frac)
        b = Xt[torch.randint(0, len(Xt), (B,), generator=gen)]
        zc = enc(pack(b, ones))                       # target: clean image
        ctx = []
        for k in range(2):
            img = shift_imgs(b, gen)
            nd = torch.randint(3, 9, (B,), generator=gen)
            ctx.append(enc(pack(img, up(patch_keep(B, nd, gen)))))
        loss_pred = sum(F.mse_loss(pred(z), zc) for z in ctx) / 2
        loss = (1 - lam) * loss_pred + lam * (sigreg(zc) + 0.5 * (sigreg(ctx[0]) + sigreg(ctx[1]))) / 2
        opt.zero_grad(); loss.backward(); opt.step(); steps += 1
        # EMA of weights for the returned encoder (short horizon early, longer late)
        d = 0.0 if frac < 0.3 else min(0.995, 1 - 1 / (1 + 0.1 * steps))
        with torch.no_grad():
            for pe, po in zip(ema.parameters(), enc.parameters()):
                pe.mul_(d).add_(po.detach(), alpha=1 - d)
    return make_encode(ema)
