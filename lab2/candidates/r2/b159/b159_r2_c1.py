# IDEA: I-JEPA-style part-latent prediction on top of masked-to-clean: besides predicting the clean view's embedding, the masked context embedding must predict (through a position-conditioned predictor) the encoder's embedding of each 4x4 QUADRANT of the target shown alone. Pure invariance lets the 16-d code drop local stroke detail that PCA keeps; predicting the latents of local parts forces the global code to stay informative about where strokes are.
# TAGS: objective, predictor, masking, views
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

def quadrant_masks():
    m = torch.zeros(4, 8, 8)
    m[0, :4, :4] = 1; m[1, :4, 4:] = 1; m[2, 4:, :4] = 1; m[3, 4:, 4:] = 1
    return m.reshape(4, 64)

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); pred = nn.Sequential(nn.Linear(EMB_DIM, 64), nn.GELU(), nn.Linear(64, EMB_DIM))
    # part predictor: context embedding + one-hot quadrant id -> embedding of that quadrant shown alone
    ppred = nn.Sequential(nn.Linear(EMB_DIM + 4, 128), nn.GELU(), nn.Linear(128, EMB_DIM))
    params = list(enc.parameters()) + list(pred.parameters()) + list(ppred.parameters())
    opt = torch.optim.AdamW(params, lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X); lam = 0.05; B = 192; QM = quadrant_masks(); eye4 = torch.eye(4)
    t0 = time.time(); T = time_budget_s * 0.8; el = 0.0; slow = 0.0
    while True:
        now = time.time() - t0; slow = max(slow, now - el); el = now
        if el + 2 * slow >= T: break
        set_lr(opt, el / T)
        b = Xt[torch.randint(0, len(Xt), (B,), generator=gen)]
        bb = torch.cat([b, b])
        m = patch_mask(2 * B, 4, 10, gen)
        ctx = torch.cat([shift(bb, gen) * m, m], 1)                    # two masked, shifted contexts
        ts = shift(b, gen)                                             # clean target, own shift
        tgt = torch.cat([ts, torch.ones_like(ts)], 1)
        q = torch.randint(0, 4, (B,), generator=gen)                   # one random quadrant per image
        qm = QM[q]
        part = torch.cat([ts * qm, qm], 1)                             # the quadrant shown alone
        z = enc(torch.cat([ctx, tgt, part]))
        zc, zt, zp = z[:2 * B], z[2 * B:3 * B], z[3 * B:]
        loss_full = F.mse_loss(pred(zc), torch.cat([zt, zt]))
        oh = eye4[q]
        loss_part = F.mse_loss(ppred(torch.cat([zc, torch.cat([oh, oh])], 1)), torch.cat([zp, zp]))
        # SIGReg on parts keeps the part latents from collapsing to a constant (which would make the task trivial)
        reg = 0.4 * sigreg(zt) + 0.2 * (sigreg(zc[:B]) + sigreg(zc[B:])) + 0.2 * sigreg(zp)
        loss = (1 - lam) * (loss_full + 0.5 * loss_part) + lam * reg
        opt.zero_grad(); loss.backward(); opt.step()
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32))
            return enc(torch.cat([x, torch.ones_like(x)], 1)).numpy()
    return encode
