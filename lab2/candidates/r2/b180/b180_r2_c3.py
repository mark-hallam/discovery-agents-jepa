# IDEA: Reduce estimator noise everywhere instead of changing the task: large batches (512, ~40% of the data) so SIGReg's characteristic-function estimate and the prediction loss are low-variance, a pre-norm residual encoder, context masks ranging from 0 to 10 dropped patches so shifted unmasked inputs are in-distribution, and encode() uses the smooth EMA teacher averaged over the 9 one-pixel shifts of each test image (test-time view averaging) so few-shot probe inputs carry less nuisance variance.
# TAGS: optimisation, architecture, target-encoder, other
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
    # (B,16) 0/1 keep map over 2x2 patches; n_drop: int or (B,) tensor of per-sample drop counts
    rank = torch.rand(B, 16, generator=gen).argsort(1).argsort(1)
    if not torch.is_tensor(n_drop): n_drop = torch.full((B,), n_drop)
    return (rank >= n_drop.unsqueeze(1)).float()

def up(keep):
    B = keep.shape[0]
    return keep.view(B, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3).reshape(B, 64)

def view(x, keep):
    m = up(keep)
    return torch.cat([x * m, m], 1)

class Block(nn.Module):
    def __init__(self, w):
        super().__init__()
        self.n = nn.LayerNorm(w); self.a = nn.Linear(w, w); self.b = nn.Linear(w, w)
    def forward(self, h): return h + self.b(F.gelu(self.a(self.n(h))))

class Encoder(nn.Module):
    # pre-norm residual MLP (~0.4M params)
    def __init__(self, w=256):
        super().__init__()
        self.inp = nn.Linear(128, w); self.blocks = nn.Sequential(Block(w), Block(w))
        self.out = nn.Sequential(nn.LayerNorm(w), nn.Linear(w, EMB_DIM))
    def forward(self, v): return self.out(self.blocks(self.inp(v)))

def set_lr(opt, frac, base=2e-3):
    lr = base * min(1.0, frac / 0.03) * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(frac, 1.0))))
    for g in opt.param_groups: g["lr"] = lr

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    t0 = time.time()
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); tea = Encoder(); tea.load_state_dict(enc.state_dict())
    for p in tea.parameters(): p.requires_grad_(False)
    pred = nn.Sequential(nn.Linear(EMB_DIM, 128), nn.GELU(), nn.Linear(128, EMB_DIM))
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=2e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X); lam = 0.05; B = min(512, len(Xt)); T = time_budget_s * 0.82
    ones = torch.ones(B, 16)
    while True:
        frac = (time.time() - t0) / T
        if frac >= 1: break
        set_lr(opt, frac)
        b = Xt[torch.randperm(len(Xt), generator=gen)[:B]]
        clean = view(b, ones)
        with torch.no_grad(): tgt = tea(clean)
        zc = enc(clean)
        loss_pred = 0; reg = sigreg(zc)
        for _ in range(2):
            nd = torch.randint(0, 11, (B,), generator=gen)       # drop 0..10 of 16 patches
            za = enc(view(shift(b, gen), patch_keep(B, nd, gen)))
            loss_pred = loss_pred + F.mse_loss(pred(za), tgt) / 2
            reg = reg + sigreg(za)
        loss = (1 - lam) * loss_pred + lam * reg / 3
        opt.zero_grad(); loss.backward(); opt.step()
        m = 0.98 + 0.018 * min(frac, 1.0)
        with torch.no_grad():
            for pt, ps in zip(tea.parameters(), enc.parameters()): pt.mul_(m).add_(ps, alpha=1 - m)
    tea.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32)); M = x.shape[0]
            img = F.pad(x.view(M, 1, 8, 8), (1, 1, 1, 1)); z = 0
            for dy in range(3):
                for dx in range(3):
                    s = img[:, 0, dy:dy + 8, dx:dx + 8].reshape(M, 64)
                    wgt = 2.0 if (dy == 1 and dx == 1) else 1.0   # unshifted image counts double
                    z = z + wgt * tea(torch.cat([s, torch.ones_like(s)], 1))
            return (z / 10.0).numpy()
    return encode
