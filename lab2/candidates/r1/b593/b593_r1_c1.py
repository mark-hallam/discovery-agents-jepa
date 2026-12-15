# IDEA: Drops the assumption that the prediction target must be the SAME image: after a warm-up, the predictor also predicts the EMA-target embedding of a latent nearest-neighbour image (graph/label-propagation idea from manifold learning), pulling same-class digits together so 10 labels per class go further. Targets are clean (unmasked) EMA embeddings, removing the masked-train/clean-test mismatch.
# TAGS: views, objective, target-encoder, data-use
import time, copy, numpy as np, torch, torch.nn as nn, torch.nn.functional as F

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

def shift(x, gen):
    # per-sample random shift by up to 1 pixel (vectorised)
    B = x.shape[0]
    img = F.pad(x.view(B, 1, 8, 8), (1, 1, 1, 1))
    d = torch.randint(0, 3, (B, 2), generator=gen)
    out = torch.empty(B, 1, 8, 8)
    for dy in range(3):
        for dx in range(3):
            m = (d[:, 0] == dy) & (d[:, 1] == dx)
            if m.any(): out[m] = img[m][:, :, dy:dy + 8, dx:dx + 8]
    return out

def drop_mask(B, gen, n_drop=4):
    keep = (torch.rand(B, 16, generator=gen).argsort(1) >= n_drop).float()
    return keep.view(B, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3)

def pack(img, mask):
    B = img.shape[0]
    return torch.cat([(img * mask).reshape(B, 64), mask.reshape(B, 64)], 1)

def make_view(x, gen):
    return pack(shift(x, gen), drop_mask(x.shape[0], gen))

def clean(x):
    return torch.cat([x, torch.ones_like(x)], 1)

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
    def forward(self, v): return self.net(v)

def ema_update(tgt, src, m):
    with torch.no_grad():
        for pt, ps in zip(tgt.parameters(), src.parameters()): pt.mul_(m).add_(ps, alpha=1 - m)

def set_lr(opt, frac, base=1e-3):
    lr = base * (0.05 + 0.95 * 0.5 * (1 + np.cos(np.pi * min(frac, 1.0))))
    for g in opt.param_groups: g['lr'] = lr

def make_encode(enc):
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32))
            return enc(clean(x)).numpy()
    return encode

def train(X, seed, time_budget_s):
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); tgt = copy.deepcopy(enc)
    for p in tgt.parameters(): p.requires_grad_(False)
    pred = nn.Sequential(nn.Linear(EMB_DIM, 64), nn.GELU(), nn.Linear(64, EMB_DIM))
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X); N = len(Xt); lam = 0.05; t0 = time.time(); steps = 0
    T = time_budget_s * 0.8; K = 4; nn_idx = None
    while True:
        frac = (time.time() - t0) / T
        if frac >= 1: break
        set_lr(opt, frac)
        if frac > 0.25 and (nn_idx is None or steps % 40 == 0):
            # refresh latent kNN graph from the EMA target encoder (learned space, not pixels)
            with torch.no_grad():
                bank = tgt(clean(Xt)); bank = bank - bank.mean(0); bank = F.normalize(bank, dim=1)
                sim = bank @ bank.T; sim.fill_diagonal_(-2)
                nn_idx = sim.topk(K, dim=1).indices
        idx = torch.randint(0, N, (256,), generator=gen); b = Xt[idx]
        za, zb = enc(make_view(b, gen)), enc(make_view(b, gen))
        with torch.no_grad():
            ts = tgt(clean(shift(b, gen).reshape(-1, 64)))
        pa, pb = pred(za), pred(zb)
        loss_pred = F.mse_loss(pa, ts) + F.mse_loss(pb, ts)
        if nn_idx is not None:
            alpha = 0.6 * min(1.0, (frac - 0.25) / 0.25)
            j = nn_idx[idx, torch.randint(0, K, (256,), generator=gen)]
            with torch.no_grad():
                tn = tgt(clean(shift(Xt[j], gen).reshape(-1, 64)))
            loss_pred = loss_pred + alpha * (F.mse_loss(pa, tn) + F.mse_loss(pb, tn))
        loss = (1 - lam) * loss_pred + lam * (sigreg(za) + sigreg(zb)) / 2
        opt.zero_grad(); loss.backward(); opt.step(); steps += 1
        ema_update(tgt, enc, 0.99)
    return make_encode(enc)
