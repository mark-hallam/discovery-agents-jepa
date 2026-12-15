# IDEA: Build on the Sinkhorn-prototype winner, but take the code target from an EMA teacher that sees the CLEAN image (exactly what encode() sees), so masked/shifted views predict a low-noise transport assignment; three prototype heads at different granularities (12, 30, 80 clusters, a coarse-to-fine hierarchy as in multi-resolution clustering) so the latent carves digit classes and their writing styles at once.
# TAGS: target-encoder, objective, predictor, regularizer
import time, copy, numpy as np, torch, torch.nn as nn, torch.nn.functional as F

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

def shifted_bank(Xt):
    # all 9 one-pixel shifts of every image, (9, N, 64)
    N = Xt.shape[0]
    img = F.pad(Xt.view(N, 1, 8, 8), (1, 1, 1, 1))
    return torch.stack([img[:, 0, dy:dy + 8, dx:dx + 8].reshape(N, 64) for dy in range(3) for dx in range(3)])

def make_view(bank, idx, gen, n_drop=4):
    # per-sample random shift, then drop n_drop of 16 2x2 patches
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
    # MLP + non-affine BatchNorm on the 16-d output (centres latents so the sphere is used)
    def __init__(self, h=384):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, h), nn.GELU(), nn.Linear(h, h), nn.GELU(), nn.Linear(h, EMB_DIM))
        self.bn = nn.BatchNorm1d(EMB_DIM, affine=False)
    def forward(self, v): return self.bn(self.net(v))

def set_lr(opt, base, frac):
    lr = base * min(1.0, frac / 0.03) * (0.5 * (1 + np.cos(np.pi * min(frac, 1.0))) * 0.95 + 0.05)
    for g in opt.param_groups: g['lr'] = lr

@torch.no_grad()
def sinkhorn(scores, eps=0.05, iters=3):
    Q = torch.exp((scores - scores.max()) / eps).T   # (K, B)
    Q = Q / Q.sum()
    K, B = Q.shape
    for _ in range(iters):
        Q = Q / Q.sum(1, keepdim=True) / K
        Q = Q / Q.sum(0, keepdim=True) / B
    return (Q * B).T

@torch.no_grad()
def ema_update(tgt, enc, m):
    for pt_, po in zip(tgt.parameters(), enc.parameters()): pt_.mul_(m).add_(po, alpha=1 - m)
    for bt, bo in zip(tgt.buffers(), enc.buffers()): bt.copy_(bo)

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    t0 = time.time()
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); tgt = copy.deepcopy(enc)
    for p in tgt.parameters(): p.requires_grad_(False)
    pred = nn.Sequential(nn.Linear(EMB_DIM, 128), nn.GELU(), nn.Linear(128, EMB_DIM))
    KS = [12, 30, 80]; heads = nn.ModuleList([nn.Linear(EMB_DIM, k, bias=False) for k in KS])
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()) + list(heads.parameters()), lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X.astype(np.float32)); N = len(Xt); bank = shifted_bank(Xt)
    temp = 0.1; budget = time_budget_s * 0.8; steps = 0
    while True:
        frac = (time.time() - t0) / budget
        if frac >= 1: break
        set_lr(opt, 1e-3, frac)
        with torch.no_grad():
            for h in heads: h.weight.copy_(F.normalize(h.weight, dim=1))
        idx = torch.randint(0, N, (256,), generator=gen)
        clean = full_view(Xt[idx])
        ra = enc(make_view(bank, idx, gen, 4)); rb = enc(make_view(bank, idx, gen, 7)); rc = enc(clean)
        za, zb, zc = F.normalize(ra, dim=1), F.normalize(rb, dim=1), F.normalize(rc, dim=1)
        with torch.no_grad():
            tgt.train(); zt = F.normalize(tgt(clean), dim=1)
        pa, pb = F.normalize(pred(za), dim=1), F.normalize(pred(zb), dim=1)
        loss_code = 0.; loss_direct = 0.
        for h in heads:
            q = sinkhorn(h(zt).detach())
            loss_code = loss_code - (q * F.log_softmax(h(pa) / temp, 1)).sum(1).mean() - (q * F.log_softmax(h(pb) / temp, 1)).sum(1).mean()
            # online clean latent is tied to the teacher's codes too (keeps prototypes on the encoder's manifold)
            loss_direct = loss_direct - (q * F.log_softmax(h(zc) / temp, 1)).sum(1).mean()
        loss_code = loss_code / len(heads); loss_direct = loss_direct / len(heads)
        loss_lat = (2 - 2 * (pa * zt).sum(1)).mean() + (2 - 2 * (pb * zt).sum(1)).mean()
        loss = loss_code + 0.3 * loss_lat + 0.5 * loss_direct + 0.1 * (sigreg(ra) + sigreg(rb) + sigreg(rc)) / 3
        opt.zero_grad(); loss.backward(); opt.step(); steps += 1
        ema_update(tgt, enc, 0.98 + 0.018 * min(1.0, frac * 1.5))   # momentum 0.98 -> 0.998
    with torch.no_grad():   # recalibrate the teacher's BatchNorm on clean images only (what encode() sees)
        tgt.bn.reset_running_stats(); tgt.bn.momentum = None; tgt.train(); tgt(full_view(Xt))
    tgt.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32))
            return (F.normalize(tgt(full_view(x)), dim=1) * 4.0).numpy()
    return encode
