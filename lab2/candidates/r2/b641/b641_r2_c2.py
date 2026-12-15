# IDEA: Question the assumption that the target is the latent of the image itself. Borrow mean-shift / modern-Hopfield retrieval: an EMA teacher keeps a bank of clean-image latents for all 1,300 images, and each masked view must predict the image's latent after one soft mean-shift step through that bank (attention over its top-k latent neighbours), i.e. the nearest density mode. Prediction then pulls views toward cluster modes, compacting classes for the 10-shot probe, while BN+SIGReg prevents mode collapse.
# TAGS: target-encoder, objective, data-use, regularizer
import time, math, copy, numpy as np, torch, torch.nn as nn, torch.nn.functional as F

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

def shifted_bank(Xt):
    # all 9 one-pixel shifts of every image, (9, N, 64); index 4 is the unshifted image
    N = Xt.shape[0]
    img = F.pad(Xt.view(N, 1, 8, 8), (1, 1, 1, 1))
    return torch.stack([img[:, 0, dy:dy + 8, dx:dx + 8].reshape(N, 64) for dy in range(3) for dx in range(3)])

def make_view(bank, idx, gen, n_drop=4):
    B = idx.shape[0]
    s = torch.randint(0, 9, (B,), generator=gen)
    x = bank[s, idx]
    r = torch.rand(B, 16, generator=gen)
    keep = (r.argsort(1).argsort(1) >= n_drop).float()
    mask = keep.view(B, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3).reshape(B, 64)
    return torch.cat([x * mask, mask], 1)

def full_view(x):
    return torch.cat([x, torch.ones_like(x)], 1)

class Encoder(nn.Module):
    def __init__(self, h=384):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, h), nn.GELU(), nn.Linear(h, h), nn.GELU(), nn.Linear(h, EMB_DIM))
    def forward(self, v): return self.net(v)

def set_lr(opt, base, frac):
    lr = base * min(1.0, frac / 0.03) * (0.5 * (1 + np.cos(np.pi * min(frac, 1.0))) * 0.95 + 0.05)
    for g in opt.param_groups: g['lr'] = lr

def ema_update(tgt, src, m):
    with torch.no_grad():
        for pt_, po in zip(tgt.parameters(), src.parameters()): pt_.mul_(m).add_(po, alpha=1 - m)

@torch.no_grad()
def bank_latents(tgt, bn_t, Xt):
    return F.normalize(bn_t(tgt(full_view(Xt))), dim=1)

@torch.no_grad()
def mean_shift_target(zq, bank, idx, beta, k=16):
    # one Hopfield / mean-shift step of the query latent through the clean-latent bank (self excluded)
    s = zq @ bank.T
    s[torch.arange(len(idx)), idx] = -1e4
    v, j = s.topk(k, dim=1)
    w = torch.softmax(beta * v, 1)
    nb = (w.unsqueeze(-1) * bank[j]).sum(1)
    return F.normalize(nb, dim=1)

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    t0 = time.time()
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); bn = nn.BatchNorm1d(EMB_DIM, affine=False)
    tgt = copy.deepcopy(enc); bn_t = nn.BatchNorm1d(EMB_DIM, affine=False, momentum=1.0)
    for p in tgt.parameters(): p.requires_grad_(False)
    pred = nn.Sequential(nn.Linear(EMB_DIM, 128), nn.GELU(), nn.Linear(128, EMB_DIM))
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X.astype(np.float32)); N = len(Xt); bank_x = shifted_bank(Xt)
    budget = time_budget_s * 0.82; steps = 0; bank = None
    while True:
        frac = (time.time() - t0) / budget
        if frac >= 1: break
        set_lr(opt, 1e-3, frac)
        if steps % 25 == 0:
            bn_t.train(); bank = bank_latents(tgt, bn_t, Xt)   # full-data refresh, also sets teacher BN stats
        idx = torch.randint(0, N, (256,), generator=gen)
        ra = bn(enc(make_view(bank_x, idx, gen, 4))); za = F.normalize(ra, dim=1)
        rb = bn(enc(make_view(bank_x, idx, gen, 6))); zb = F.normalize(rb, dim=1)
        zt = bank[idx]
        # attractor weight ramps in after a warm-up so the bank is meaningful first
        alpha = 0.0 if frac < 0.2 else min(0.6, (frac - 0.2) * 1.5)
        tgt_ms = mean_shift_target(zt, bank, idx, beta=10.0)
        target = F.normalize((1 - alpha) * zt + alpha * tgt_ms, dim=1)
        pa, pb = F.normalize(pred(za), dim=1), F.normalize(pred(zb), dim=1)
        loss_pred = (2 - 2 * (pa * target).sum(1)).mean() + (2 - 2 * (pb * target).sum(1)).mean()
        loss_vv = (2 - 2 * (pa * zb.detach()).sum(1)).mean() + (2 - 2 * (pb * za.detach()).sum(1)).mean()
        loss = loss_pred + 0.3 * loss_vv + 0.05 * (sigreg(ra) + sigreg(rb)) / 2
        opt.zero_grad(); loss.backward(); opt.step(); steps += 1
        m = 0.95 + 0.045 * min(1.0, frac * 1.5)
        ema_update(tgt, enc, m)
    bn_t.train(); bank_latents(tgt, bn_t, Xt)   # final BN stats for the final teacher
    tgt.eval(); bn_t.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32))
            b9 = shifted_bank(x)
            z = sum(F.normalize(bn_t(tgt(full_view(b9[s]))), dim=1) for s in range(9))
            return (F.normalize(z, dim=1) * 4.0).numpy()
    return encode
