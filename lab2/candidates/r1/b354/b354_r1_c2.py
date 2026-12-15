# IDEA: Orbit-average target (Reynolds operator from invariant theory). A heavily masked, shifted student view predicts the EMA teacher's latent of the CLEAN image averaged over the whole 9-shift group orbit, a lower-variance, exactly shift-invariant target that also matches the unmasked test-time input; encode() applies the same orbit average.
# TAGS: target-encoder, views, masking, optimisation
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

def all_shifts(x):
    # x: (B,64) -> (9, B, 64): every shift by up to 1 pixel (index 4 is the identity)
    B = x.shape[0]
    img = F.pad(x.view(B, 1, 8, 8), (1, 1, 1, 1))
    return torch.stack([img[:, 0, dy:dy + 8, dx:dx + 8].reshape(B, 64) for dy in range(3) for dx in range(3)], 0)

def make_view(x, gen, n_drop=4):
    # Vectorised: per-sample random shift by up to 1 pixel, then drop n_drop of 16 2x2 patches.
    B = x.shape[0]
    sh = all_shifts(x)
    k = torch.randint(0, 9, (B,), generator=gen)
    img = sh[k, torch.arange(B)]
    order = torch.rand(B, 16, generator=gen).argsort(1)
    keep = (order >= n_drop).float()
    mask = keep.view(B, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3).reshape(B, 64)
    return torch.cat([img * mask, mask], 1)

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
    def forward(self, v): return self.net(v)

def set_lr(opt, frac, base=1e-3):
    # time-based schedule: short warmup, cosine decay over the wall-clock budget
    lr = base * min(1.0, frac / 0.03 + 0.05) * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(frac, 1.0))))
    for g in opt.param_groups: g['lr'] = lr

def orbit_embed(net, x):
    # mean embedding over all 9 one-pixel shifts of the clean (unmasked) image
    sh = all_shifts(x)                                        # (9, B, 64)
    v = torch.cat([sh, torch.ones_like(sh)], 2).reshape(-1, 128)
    return net(v).view(9, x.shape[0], -1).mean(0)

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    t0 = time.time()
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); tea = Encoder(); tea.load_state_dict(enc.state_dict())
    for p in tea.parameters(): p.requires_grad_(False)
    pred = nn.Sequential(nn.Linear(EMB_DIM, 64), nn.GELU(), nn.Linear(64, EMB_DIM))
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(np.asarray(X, dtype=np.float32)); lam = 0.05
    budget = time_budget_s * 0.85; steps = 0
    while True:
        el = time.time() - t0
        if el >= budget or steps >= 20000: break
        frac = el / budget
        set_lr(opt, frac)
        b = Xt[torch.randint(0, len(Xt), (256,), generator=gen)]
        with torch.no_grad():
            tgt = orbit_embed(tea, b)
        za, zb = enc(make_view(b, gen, n_drop=6)), enc(make_view(b, gen, n_drop=6))
        loss_pred = F.mse_loss(pred(za), tgt) + F.mse_loss(pred(zb), tgt)
        # SIGReg on the student (online) embeddings is what prevents collapse; the teacher only follows.
        loss = (1 - lam) * loss_pred + lam * (sigreg(za) + sigreg(zb)) / 2
        opt.zero_grad(); loss.backward(); opt.step(); steps += 1
        m = min(0.995, 0.9 + 0.095 * min(1.0, frac / 0.2))    # fast teacher early, slow later
        with torch.no_grad():
            for pt, ps in zip(tea.parameters(), enc.parameters()): pt.mul_(m).add_(ps, alpha=1 - m)
    tea.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(np.asarray(Xnp).astype(np.float32))
            return orbit_embed(tea, x).numpy()
    return encode
