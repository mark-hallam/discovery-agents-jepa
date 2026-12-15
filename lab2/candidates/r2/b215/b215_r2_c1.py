# IDEA: Deep-target bottleneck JEPA (data2vec-style): from the 16-d embedding of a masked view (and of the clean image) the predictor must predict the EMA teacher's high-dimensional HIDDEN-layer latents (2x256-d, batch-standardised) of the clean image, not just its 16-d output. A 16-d code that must explain a 512-d latent has to keep as much image information as possible, which is what PCA does well and plain invariance JEPA loses.
# TAGS: objective, target-encoder, predictor, masking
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
    allv = torch.stack([img[:, 0, dy:dy + 8, dx:dx + 8].reshape(B, 64) for dy in range(3) for dx in range(3)], 1)
    idx = torch.randint(0, 9, (B,), generator=gen)
    return allv[torch.arange(B), idx]

def patch_keep(B, n_drop, gen):
    # (B,16) 0/1 keep map over 2x2 patches; n_drop: (B,) tensor of per-sample drop counts
    rank = torch.rand(B, 16, generator=gen).argsort(1).argsort(1)
    return (rank >= n_drop.unsqueeze(1)).float()

def up(keep):
    B = keep.shape[0]
    return keep.view(B, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3).reshape(B, 64)

def view(x, keep):
    m = up(keep)
    return torch.cat([x * m, m], 1)

def set_lr(opt, frac, base=2e-3):
    # short warmup then cosine decay, driven by elapsed-time fraction
    lr = base * min(1.0, frac / 0.03) * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(frac, 1.0))))
    for g in opt.param_groups: g["lr"] = lr

def make_encode(enc):
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32))
            return enc(torch.cat([x, torch.ones_like(x)], 1)).numpy()
    return encode

def ema_update(tea, stu, m):
    with torch.no_grad():
        for pt, ps in zip(tea.parameters(), stu.parameters()): pt.mul_(m).add_(ps, alpha=1 - m)

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.l1 = nn.Linear(128, 256); self.l2 = nn.Linear(256, 256); self.l3 = nn.Linear(256, EMB_DIM)
    def feats(self, v):
        h1 = F.gelu(self.l1(v)); h2 = F.gelu(self.l2(h1))
        return self.l3(h2), h1, h2
    def forward(self, v): return self.feats(v)[0]

def standardise(h):
    return (h - h.mean(0, keepdim=True)) / (h.std(0, keepdim=True) + 1e-4)

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); tea = Encoder(); tea.load_state_dict(enc.state_dict())
    for p in tea.parameters(): p.requires_grad_(False)
    pred = nn.Sequential(nn.Linear(EMB_DIM, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, 512 + EMB_DIM))
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=2e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X); lam = 0.05; t0 = time.time(); B = 256; T = time_budget_s * 0.85
    ones = torch.ones(B, 16)
    while True:
        frac = (time.time() - t0) / T
        if frac >= 1: break
        set_lr(opt, frac)
        b = Xt[torch.randint(0, len(Xt), (B,), generator=gen)]
        clean = view(b, ones)
        with torch.no_grad():
            tz, th1, th2 = tea.feats(clean)
            tgt_h = torch.cat([standardise(th1), standardise(th2)], 1)      # deep latent target (512-d)
        zc = enc(clean)
        nd = torch.randint(3, 10, (B,), generator=gen)                      # drop 3..9 of 16 patches
        za = enc(view(shift(b, gen), patch_keep(B, nd, gen)))
        pa, pc = pred(za), pred(zc)
        loss_deep = (F.mse_loss(pa[:, :512], tgt_h) + F.mse_loss(pc[:, :512], tgt_h)) / 2
        loss_out = F.mse_loss(pa[:, 512:], tz)                              # usual masked -> clean embedding prediction
        loss = (1 - lam) * (loss_deep + 0.5 * loss_out) + lam * (sigreg(zc) + sigreg(za)) / 2
        opt.zero_grad(); loss.backward(); opt.step()
        ema_update(tea, enc, 0.99 + 0.009 * min(frac, 1.0))
    return make_encode(enc)
