# IDEA: Combine the round-1 winner (Sinkhorn-prototype swapped prediction, 0.878) with a clean-image EMA teacher: the teacher sees the unmasked unshifted image (what encode() sees) and its equal-mass prototype assignment is the main target that every masked view must predict, removing the train/test mismatch and the noise of corrupted-view targets. encode() returns the EMA teacher's sphere embedding averaged over the 9 one-pixel shifts (Rao-Blackwellising the shift nuisance).
# TAGS: target-encoder, objective, predictor, regularizer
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
def sinkhorn(scores, eps=0.05, iters=3):
    Q = torch.exp((scores - scores.max()) / eps).T
    Q = Q / Q.sum()
    K, B = Q.shape
    for _ in range(iters):
        Q = Q / Q.sum(1, keepdim=True) / K
        Q = Q / Q.sum(0, keepdim=True) / B
    return (Q * B).T

def ce(q, logits):
    return -(q * F.log_softmax(logits, 1)).sum(1).mean()

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    t0 = time.time()
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); bn = nn.BatchNorm1d(EMB_DIM, affine=False)
    tgt = copy.deepcopy(enc); bn_t = nn.BatchNorm1d(EMB_DIM, affine=False)
    for p in tgt.parameters(): p.requires_grad_(False)
    pred = nn.Sequential(nn.Linear(EMB_DIM, 128), nn.GELU(), nn.Linear(128, EMB_DIM))
    NPROTO = 40; protos = nn.Linear(EMB_DIM, NPROTO, bias=False)
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()) + list(protos.parameters()), lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X.astype(np.float32)); N = len(Xt); bank = shifted_bank(Xt)
    temp = 0.1; budget = time_budget_s * 0.82; steps = 0
    while True:
        frac = (time.time() - t0) / budget
        if frac >= 1: break
        set_lr(opt, 1e-3, frac)
        with torch.no_grad(): protos.weight.copy_(F.normalize(protos.weight, dim=1))
        idx = torch.randint(0, N, (256,), generator=gen)
        ra = bn(enc(make_view(bank, idx, gen, 4))); za = F.normalize(ra, dim=1)
        rb = bn(enc(make_view(bank, idx, gen, 6))); zb = F.normalize(rb, dim=1)
        with torch.no_grad():
            zt = F.normalize(bn_t(tgt(full_view(Xt[idx]))), dim=1)
            qt = sinkhorn(protos(zt))
            qa, qb = sinkhorn(protos(za)), sinkhorn(protos(zb))
        pa, pb = F.normalize(pred(za), dim=1), F.normalize(pred(zb), dim=1)
        # main: every masked view predicts the clean teacher's assignment and latent
        loss_t = ce(qt, protos(pa) / temp) + ce(qt, protos(pb) / temp)
        loss_lat = (2 - 2 * (pa * zt).sum(1)).mean() + (2 - 2 * (pb * zt).sum(1)).mean()
        # round-1 swapped view-to-view term, kept at half weight
        loss_sw = ce(qb, protos(pa) / temp) + ce(qa, protos(pb) / temp)
        loss_direct = ce(qt, protos(za) / temp) + ce(qt, protos(zb) / temp)
        loss = loss_t + 0.5 * loss_sw + 0.3 * loss_lat + 0.5 * loss_direct + 0.1 * (sigreg(ra) + sigreg(rb)) / 2
        opt.zero_grad(); loss.backward(); opt.step(); steps += 1
        m = 0.95 + 0.045 * min(1.0, frac * 1.5)      # EMA momentum 0.95 -> 0.995
        ema_update(tgt, enc, m)
    tgt.eval(); bn_t.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32))
            b9 = shifted_bank(x)
            z = sum(F.normalize(bn_t(tgt(full_view(b9[s]))), dim=1) for s in range(9))
            return (F.normalize(z, dim=1) * 4.0).numpy()
    return encode
