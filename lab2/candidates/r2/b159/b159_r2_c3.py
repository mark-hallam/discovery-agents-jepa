# IDEA: Weight-averaged teacher used at probe time: masked contexts predict the clean-view embedding of a slow EMA copy of the encoder (stop-grad), and encode() uses that EMA encoder, averaging its embedding over the centred image and its four 1-pixel shifts. Averaging over weights and over shifts removes training and position noise from the 16-d code, which matters most when the probe has only 10 labels per class.
# TAGS: target-encoder, optimisation, other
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

_AR = torch.arange(8)

def shift(x, gen):
    # per-sample random shift by up to 1 pixel (vectorised); returns (B, 64)
    B = x.shape[0]
    img = F.pad(x.view(B, 8, 8), (1, 1, 1, 1))
    dy = torch.randint(0, 3, (B,), generator=gen); dx = torch.randint(0, 3, (B,), generator=gen)
    rows = (dy[:, None] + _AR)[:, :, None].expand(B, 8, 8)
    cols = (dx[:, None] + _AR)[:, None, :].expand(B, 8, 8)
    return img[torch.arange(B)[:, None, None], rows, cols].reshape(B, 64)

def patch_mask(B, lo, hi, gen):
    # drop a random number in [lo, hi] of the 16 2x2 patches per sample; (B, 64) keep mask
    rank = torch.rand(B, 16, generator=gen).argsort(1).argsort(1)
    k = torch.randint(lo, hi + 1, (B, 1), generator=gen)
    keep = (rank >= k).float()
    return keep.view(B, 4, 4).repeat_interleave(2, 1).repeat_interleave(2, 2).reshape(B, 64)

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
    def forward(self, v): return self.net(v)

def set_lr(opt, frac, base=2e-3, warm=0.03):
    lr = base * (frac / warm if frac < warm else 0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(1.0, (frac - warm) / (1 - warm)))))
    for g in opt.param_groups: g['lr'] = lr

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); pred = nn.Sequential(nn.Linear(EMB_DIM, 64), nn.GELU(), nn.Linear(64, EMB_DIM))
    tea = copy.deepcopy(enc)
    for p in tea.parameters(): p.requires_grad_(False)
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X); lam = 0.05; B = 256
    t0 = time.time(); T = time_budget_s * 0.78; el = 0.0; slow = 0.0
    while True:
        now = time.time() - t0; slow = max(slow, now - el); el = now
        if el + 2 * slow >= T: break
        frac = el / T
        set_lr(opt, frac)
        b = Xt[torch.randint(0, len(Xt), (B,), generator=gen)]
        bb = torch.cat([b, b])
        m = patch_mask(2 * B, 4, 10, gen)
        ctx = torch.cat([shift(bb, gen) * m, m], 1)
        ts = shift(b, gen)
        tgt = torch.cat([ts, torch.ones_like(ts)], 1)
        z = enc(torch.cat([ctx, tgt])); zc, zo = z[:2 * B], z[2 * B:]
        with torch.no_grad(): zt = tea(tgt)                            # EMA target on the clean view
        # predict the teacher's clean embedding; a small online-target term keeps the online
        # clean embeddings tied to what SIGReg shapes
        loss_pred = F.mse_loss(pred(zc), torch.cat([zt, zt])) + 0.3 * F.mse_loss(pred(zc), torch.cat([zo, zo]))
        reg = 0.5 * sigreg(zo) + 0.25 * (sigreg(zc[:B]) + sigreg(zc[B:]))
        loss = (1 - lam) * loss_pred + lam * reg
        opt.zero_grad(); loss.backward(); opt.step()
        mom = 0.9 if frac < 0.05 else 0.99                             # fast start, then slow average
        with torch.no_grad():
            for pt_, po in zip(tea.parameters(), enc.parameters()): pt_.mul_(mom).add_(po, alpha=1 - mom)
    tea.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32)); M = x.shape[0]
            img = F.pad(x.view(M, 8, 8), (1, 1, 1, 1))
            out = 0.0; wsum = 0.0
            for dy, dx, w in [(1, 1, 2.0), (0, 1, 0.5), (2, 1, 0.5), (1, 0, 0.5), (1, 2, 0.5)]:
                v = img[:, dy:dy + 8, dx:dx + 8].reshape(M, 64)
                out = out + w * tea(torch.cat([v, torch.ones_like(v)], 1)); wsum += w
            return (out / wsum).numpy()
    return encode
