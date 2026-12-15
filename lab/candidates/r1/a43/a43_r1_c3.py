# IDEA: Watch the curve and keep the best rep: train with a Polyak/EMA copy of the weights and, every 50 steps, score the EMA model's JEPA loss (prediction + SIGReg) on a held-out unlabeled 10% split with fixed views; return the best-scoring checkpoint. Small consistent gains are kept and late overtraining on 1,300 images is discarded.
# TAGS: optimisation, other
import time, copy, numpy as np, torch, torch.nn as nn, torch.nn.functional as F

EMB_DIM = 16

def sigreg(z, n_dirs=64, n_t=17):
    # Epps-Pulley statistic of random 1-D projections against N(0,1)
    D = z.shape[1]
    A = torch.randn(D, n_dirs, device=z.device); A = A / A.norm(dim=0, keepdim=True)
    p = z @ A                                     # (N, n_dirs)
    t = torch.linspace(-5, 5, n_t, device=z.device)
    pt = p.unsqueeze(-1) * t                      # (N, n_dirs, n_t)
    re = torch.cos(pt).mean(0); im = torch.sin(pt).mean(0)
    target = torch.exp(-0.5 * t ** 2)
    err = (re - target) ** 2 + im ** 2
    w = torch.exp(-0.5 * t ** 2)
    return torch.trapezoid(err * w, t, dim=-1).mean() * z.shape[0]

def make_view(x, gen):
    # x: (B, 64). Random shift by up to 1 pixel, then drop 4 of 16 2x2 patches.
    B = x.shape[0]
    img = x.view(B, 1, 8, 8)
    img = F.pad(img, (1, 1, 1, 1))
    dx, dy = torch.randint(0, 3, (2,), generator=gen).tolist()
    img = img[:, :, dy:dy + 8, dx:dx + 8]
    keep = torch.ones(B, 16)
    for b in range(B):
        keep[b, torch.randperm(16, generator=gen)[:4]] = 0
    mask = keep.view(B, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3)
    img = img * mask
    return torch.cat([img.reshape(B, 64), mask.reshape(B, 64)], 1)

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
    def forward(self, v): return self.net(v)

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); pred = nn.Sequential(nn.Linear(EMB_DIM, 64), nn.GELU(), nn.Linear(64, EMB_DIM))
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=1e-3, weight_decay=1e-4)
    # hold out an unlabeled monitor split with fixed views to watch the training curve for overtraining
    perm = torch.randperm(len(X), generator=gen); n_mon = max(64, len(X) // 10)
    Xall = torch.from_numpy(X); Xm = Xall[perm[:n_mon]]; Xt = Xall[perm[n_mon:]]
    mon_a, mon_b = make_view(Xm, gen), make_view(Xm, gen)
    ema_enc, ema_pred = copy.deepcopy(enc), copy.deepcopy(pred)
    for p in list(ema_enc.parameters()) + list(ema_pred.parameters()): p.requires_grad_(False)
    def mon_loss():
        with torch.no_grad():
            za, zb = ema_enc(mon_a), ema_enc(mon_b)
            lp = F.mse_loss(ema_pred(za), zb) + F.mse_loss(ema_pred(zb), za)
            rng = torch.get_rng_state(); torch.manual_seed(seed + 7)  # fixed SIGReg directions so checks are comparable
            sr = (sigreg(za) + sigreg(zb)) / 2
            torch.set_rng_state(rng)
            return ((1 - lam) * lp + lam * sr).item()
    lam = 0.05; t0 = time.time(); steps = 0; budget = time_budget_s * 0.82
    best, best_state = float('inf'), None; decay = 0.99
    while time.time() - t0 < budget and steps < 4000:
        b = Xt[torch.randint(0, len(Xt), (256,), generator=gen)]
        za, zb = enc(make_view(b, gen)), enc(make_view(b, gen))
        loss_pred = F.mse_loss(pred(za), zb) + F.mse_loss(pred(zb), za)
        loss = (1 - lam) * loss_pred + lam * (sigreg(za) + sigreg(zb)) / 2
        opt.zero_grad(); loss.backward(); opt.step(); steps += 1
        with torch.no_grad():
            for m_, e_ in ((enc, ema_enc), (pred, ema_pred)):
                for p, q in zip(m_.parameters(), e_.parameters()): q.mul_(decay).add_(p, alpha=1 - decay)
        if steps % 50 == 0 and steps >= 200:
            ml = mon_loss()
            if ml < best: best, best_state = ml, copy.deepcopy(ema_enc.state_dict())
    if best_state is not None: enc.load_state_dict(best_state)
    elif steps >= 100: enc.load_state_dict(ema_enc.state_dict())
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32))
            v = torch.cat([x, torch.ones_like(x)], 1)
            return enc(v).numpy()
    return encode
