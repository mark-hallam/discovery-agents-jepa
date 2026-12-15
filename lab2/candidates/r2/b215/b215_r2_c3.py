# IDEA: Prototype-code latent prediction: on top of masked -> clean embedding prediction, the student's masked view must predict the EMA teacher's sharpened, centred soft assignment of the CLEAN image over 40 learned prototypes living in the 16-d embedding space (DINO-style latent code as target). Predicting a discrete-ish latent code makes the 16-d space cluster into digit-like groups, which is what a 10-labels-per-class linear probe needs, while SIGReg still stops collapse.
# TAGS: objective, target-encoder, regularizer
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

K = 40

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
        self.proto = nn.Linear(EMB_DIM, K, bias=False)
    def forward(self, v): return self.net(v)
    def logits(self, z):
        return F.normalize(z, dim=1) @ F.normalize(self.proto.weight, dim=1).t()   # cosine to prototypes

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); tea = Encoder(); tea.load_state_dict(enc.state_dict())
    for p in tea.parameters(): p.requires_grad_(False)
    pred = nn.Sequential(nn.Linear(EMB_DIM, 128), nn.GELU(), nn.Linear(128, EMB_DIM))
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=2e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X); lam = 0.05; t0 = time.time(); B = 256; T = time_budget_s * 0.85
    ones = torch.ones(B, 16); center = torch.zeros(K); ts, tt = 0.1, 0.05
    while True:
        frac = (time.time() - t0) / T
        if frac >= 1: break
        set_lr(opt, frac)
        b = Xt[torch.randint(0, len(Xt), (B,), generator=gen)]
        clean = view(b, ones)
        with torch.no_grad():
            tgt = tea(clean); tl = tea.logits(tgt)
            q = F.softmax((tl - center) / tt, 1)                 # teacher's latent code for the clean image
            center = 0.9 * center + 0.1 * tl.mean(0)
        zc = enc(clean)
        loss_pred = 0; loss_code = 0; reg = sigreg(zc)
        for _ in range(2):
            nd = torch.randint(4, 11, (B,), generator=gen)       # drop 4..10 of 16 patches
            za = enc(view(shift(b, gen), patch_keep(B, nd, gen)))
            pa = pred(za)
            loss_pred = loss_pred + F.mse_loss(pa, tgt) / 2
            loss_code = loss_code - (q * F.log_softmax(enc.logits(pa) / ts, 1)).sum(1).mean() / 2
            reg = reg + sigreg(za)
        w = 0.3 * min(1.0, max(0.0, (frac - 0.1) / 0.2))        # ramp the code loss in after a short warm-up
        loss = (1 - lam) * (loss_pred + w * loss_code) + lam * reg / 3
        opt.zero_grad(); loss.backward(); opt.step()
        ema_update(tea, enc, 0.99 + 0.009 * min(frac, 1.0))
    return make_encode(enc)
