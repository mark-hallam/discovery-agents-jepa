# IDEA: Assumption dropped: "the target and the probed encoder must be the online network". Masked contexts predict the clean-image latent of a slow EMA teacher (stable targets in a tiny-data regime), SIGReg keeps the online clean latents Gaussian, and the probe reads the teacher, a temporal ensemble of the encoder that is smoother and less overfit to 1,300 images.
# TAGS: target-encoder, optimisation, views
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
    # cosine decay driven by elapsed fraction of the time budget
    lr = base * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(frac, 1.0))))
    for g in opt.param_groups: g['lr'] = lr

def train(X, seed, time_budget_s):
    t_entry = time.time(); torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); pred = nn.Sequential(nn.Linear(EMB_DIM, 64), nn.GELU(), nn.Linear(64, EMB_DIM))
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=1e-3, weight_decay=1e-4)
    teacher = copy.deepcopy(enc)
    for p in teacher.parameters(): p.requires_grad_(False)
    Xt = torch.from_numpy(X); lam = 0.05; t0 = t_entry; budget = time_budget_s * 0.8
    ones = torch.ones(256, 64)
    while True:
        el = time.time() - t0
        if el >= budget: break
        frac = el / budget; set_lr(opt, frac)
        mom = 1 - 0.02 * 0.5 * (1 + math.cos(math.pi * min(frac, 1.0)))   # 0.98 -> 1.0
        b = Xt[torch.randint(0, len(Xt), (256,), generator=gen)]
        zc = enc(pack(b, ones))                                   # online clean latent (regularised)
        with torch.no_grad(): zt = teacher(pack(b, ones))         # slow EMA teacher: clean target
        za = enc(pack(shift(b, gen), up(rand_keep(256, 6, gen)))) # two masked/shifted contexts
        zb = enc(pack(shift(b, gen), up(rand_keep(256, 6, gen))))
        loss_pred = F.mse_loss(pred(za), zt) + F.mse_loss(pred(zb), zt) + 0.5 * F.mse_loss(zc, zt)
        loss = (1 - lam) * loss_pred + lam * (sigreg(zc) + 0.5 * (sigreg(za) + sigreg(zb))) / 2
        opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            for pt_, ps_ in zip(teacher.parameters(), enc.parameters()): pt_.mul_(mom).add_(ps_, alpha=1 - mom)
    return make_encode(teacher)
