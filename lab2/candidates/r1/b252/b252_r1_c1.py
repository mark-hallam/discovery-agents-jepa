# IDEA: Asymmetric clean-target JEPA: heavily masked/shifted student views predict the EMA-teacher embedding of the CLEAN, unshifted image (the exact input distribution used at encode time), removing the train/test view mismatch; SIGReg is applied to the online clean embedding too.
# TAGS: target-encoder, views, masking
import time, numpy as np, torch, torch.nn as nn, torch.nn.functional as F

EMB_DIM = 16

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

def shift_all(x):
    # x: (B,64) -> (9,B,64): all shifts by up to 1 pixel
    B = x.shape[0]
    img = F.pad(x.view(B, 1, 8, 8), (1, 1, 1, 1))
    return torch.stack([img[:, 0, dy:dy + 8, dx:dx + 8].reshape(B, 64) for dy in range(3) for dx in range(3)])

def make_view(x, gen, n_drop=4, shift=True):
    # per-sample random shift (vectorised), then drop n_drop of 16 2x2 patches (n_drop=0: clean view)
    B = x.shape[0]
    if shift:
        s = torch.randint(0, 9, (B,), generator=gen)
        img = shift_all(x)[s, torch.arange(B)]
    else:
        img = x
    if n_drop > 0:
        r = torch.rand(B, 16, generator=gen)
        keep = (r.argsort(1).argsort(1) >= n_drop).float()
    else:
        keep = torch.ones(B, 16)
    mask = keep.view(B, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3).reshape(B, 64)
    return torch.cat([img * mask, mask], 1)

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
    def forward(self, v): return self.net(v)

def clean(x): return torch.cat([x, torch.ones_like(x)], 1)

def train(X, seed, time_budget_s):
    torch.set_num_threads(1)
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); tgt = Encoder(); tgt.load_state_dict(enc.state_dict())
    for p in tgt.parameters(): p.requires_grad_(False)
    pred = nn.Sequential(nn.Linear(EMB_DIM, 64), nn.GELU(), nn.Linear(64, EMB_DIM))
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X); lam = 0.05; t0 = time.time(); T = time_budget_s * 0.82
    while True:
        frac = (time.time() - t0) / T
        if frac >= 1: break
        for g in opt.param_groups: g['lr'] = 1e-3 * (0.05 + 0.95 * 0.5 * (1 + np.cos(np.pi * frac)))
        b = Xt[torch.randint(0, len(Xt), (256,), generator=gen)]
        za = enc(make_view(b, gen, n_drop=6)); zb = enc(make_view(b, gen, n_drop=6))
        zc = enc(clean(b))
        with torch.no_grad(): zt = tgt(clean(b))
        loss_pred = F.mse_loss(pred(za), zt) + F.mse_loss(pred(zb), zt) + 0.5 * F.mse_loss(zc, zt)
        loss = (1 - lam) * loss_pred + lam * (sigreg(za) + sigreg(zb) + 2 * sigreg(zc)) / 4
        opt.zero_grad(); loss.backward(); opt.step()
        m = 0.98 + 0.019 * min(frac, 1.0)
        with torch.no_grad():
            for pt_, po in zip(tgt.parameters(), enc.parameters()): pt_.mul_(m).add_(po.detach(), alpha=1 - m)
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            return enc(clean(torch.from_numpy(Xnp.astype(np.float32)))).numpy()
    return encode
