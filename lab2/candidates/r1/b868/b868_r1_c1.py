# IDEA: Question the assumption that both views must be corrupted: the probe only ever sees clean images, so make the prediction target the embedding of the CLEAN unshifted image (context = masked+shifted view). The encoder is now trained on the test-time input distribution and SIGReg shapes the clean embeddings directly; also uses the whole time budget with a cosine schedule.
# TAGS: views, target-encoder, objective, optimisation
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

def make_view(x, gen, n_drop=4):
    # Vectorised: per-sample random shift (up to 1 px) and per-sample drop of n_drop of 16 2x2 patches.
    B = x.shape[0]
    img = F.pad(x.view(B, 1, 8, 8), (1, 1, 1, 1))
    crops = torch.stack([img[:, 0, dy:dy + 8, dx:dx + 8] for dy in range(3) for dx in range(3)], 1)  # (B,9,8,8)
    sel = torch.randint(0, 9, (B,), generator=gen)
    img = crops[torch.arange(B), sel]
    order = torch.rand(B, 16, generator=gen).argsort(1)
    keep = torch.ones(B, 16); keep.scatter_(1, order[:, :n_drop], 0.0)
    mask = keep.view(B, 4, 4).repeat_interleave(2, 1).repeat_interleave(2, 2)
    img = img * mask
    return torch.cat([img.reshape(B, 64), mask.reshape(B, 64)], 1)

def clean_view(x):
    return torch.cat([x, torch.ones_like(x)], 1)

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
    def forward(self, v): return self.net(v)

def set_lr(opt, base, frac):
    lr = base * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(frac, 1.0))))
    for g in opt.param_groups: g['lr'] = lr

def make_encode(enc):
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32))
            return enc(clean_view(x)).numpy()
    return encode

def train(X, seed, time_budget_s):
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); pred = nn.Sequential(nn.Linear(EMB_DIM, 64), nn.GELU(), nn.Linear(64, EMB_DIM))
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X); lam = 0.05; t0 = time.time(); T = time_budget_s * 0.85
    while True:
        el = time.time() - t0
        if el >= T: break
        set_lr(opt, 1e-3, el / T)
        b = Xt[torch.randint(0, len(Xt), (256,), generator=gen)]
        zc = enc(clean_view(b))                       # target: clean image latent (gradients flow, SIGReg prevents collapse)
        za, zb = enc(make_view(b, gen)), enc(make_view(b, gen))
        loss_pred = F.mse_loss(pred(za), zc) + F.mse_loss(pred(zb), zc)
        loss = (1 - lam) * loss_pred + lam * (sigreg(zc) + 0.5 * sigreg(za) + 0.5 * sigreg(zb)) / 2
        opt.zero_grad(); loss.backward(); opt.step()
    return make_encode(enc)
