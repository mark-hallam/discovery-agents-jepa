# IDEA: Replace forced invariance with equivariance (group-action conditioning, as in world models): the predictor is told both views' shift and patch-mask, so it maps z_a to z_b under a known transformation instead of the encoder having to discard everything the two views disagree on; the encoder can then keep fine stroke/position detail a few-shot probe can use.
# TAGS: predictor, views
import time, numpy as np, torch, torch.nn as nn, torch.nn.functional as F

EMB_DIM = 16
COND = 16 + 9  # patch-keep mask + shift one-hot

def sigreg(z, n_dirs=64, n_t=17):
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

def make_view(x, gen):
    # per-sample random shift (up to 1 px) and drop 4 of 16 2x2 patches; also return the transform code
    B = x.shape[0]
    img = F.pad(x.view(B, 1, 8, 8), (1, 1, 1, 1))
    shifts = torch.stack([img[:, 0, dy:dy + 8, dx:dx + 8].reshape(B, 64) for dy in range(3) for dx in range(3)], 1)
    s = torch.randint(0, 9, (B,), generator=gen)
    xs = shifts[torch.arange(B), s]
    rank = torch.rand(B, 16, generator=gen).argsort(1).argsort(1)
    keep = (rank >= 4).float()
    mask = keep.view(B, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3).reshape(B, 64)
    code = torch.cat([keep, F.one_hot(s, 9).float()], 1)
    return torch.cat([xs * mask, mask], 1), code

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
    def forward(self, v): return self.net(v)

class Predictor(nn.Module):
    # z_b_hat = z_a + f(z_a, code_a, code_b): residual map under a known transformation
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(EMB_DIM + 2 * COND, 128), nn.GELU(), nn.Linear(128, 128), nn.GELU(), nn.Linear(128, EMB_DIM))
    def forward(self, z, ca, cb): return z + self.net(torch.cat([z, ca, cb], 1))

def train(X, seed, time_budget_s):
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); pred = Predictor()
    params = list(enc.parameters()) + list(pred.parameters())
    opt = torch.optim.AdamW(params, lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X).float(); lam = 0.05; t0 = time.time(); T = time_budget_s * 0.8
    while True:
        frac = (time.time() - t0) / T
        if frac >= 1: break
        for g in opt.param_groups: g['lr'] = 1e-3 * (0.5 * (1 + np.cos(np.pi * min(frac, 1))) * 0.95 + 0.05)
        b = Xt[torch.randint(0, len(Xt), (256,), generator=gen)]
        va, ca = make_view(b, gen); vb, cb = make_view(b, gen)
        za, zb = enc(va), enc(vb)
        loss_pred = F.mse_loss(pred(za, ca, cb), zb) + F.mse_loss(pred(zb, cb, ca), za)
        loss = (1 - lam) * loss_pred + lam * (sigreg(za) + sigreg(zb)) / 2
        opt.zero_grad(); loss.backward(); opt.step()
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32))
            v = torch.cat([x, torch.ones_like(x)], 1)
            return enc(v).numpy()
    return encode
