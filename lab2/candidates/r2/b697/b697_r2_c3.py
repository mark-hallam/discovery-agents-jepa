# IDEA: Borrow weight sharing and Rao-Blackwellisation from signal processing / statistics: a small translation-equivariant conv encoder is trained with the optimal-transport prototype-code prediction objective (best round-1 JEPA), and encode() returns the normalised average latent over all 9 one-pixel shifts of the image, so the 1-pixel shift nuisance is integrated out exactly rather than only learned away.
# TAGS: architecture, objective, other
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

def shifted_bank(Xt):
    # all 9 one-pixel shifts of every image, (9, N, 64)
    N = Xt.shape[0]
    img = F.pad(Xt.view(N, 1, 8, 8), (1, 1, 1, 1))
    return torch.stack([img[:, 0, dy:dy + 8, dx:dx + 8].reshape(N, 64) for dy in range(3) for dx in range(3)])

def make_view(bank, idx, gen, n_drop=4):
    # per-sample random shift, then drop n_drop of 16 2x2 patches (vectorised)
    B = idx.shape[0]
    s = torch.randint(0, 9, (B,), generator=gen)
    x = bank[s, idx]
    r = torch.rand(B, 16, generator=gen)
    keep = (r.argsort(1).argsort(1) >= n_drop).float()
    mask = keep.view(B, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3).reshape(B, 64)
    return torch.cat([x * mask, mask], 1)

def full_view(x):
    return torch.cat([x, torch.ones_like(x)], 1)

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

def xent(q, logits):
    return -(q * F.log_softmax(logits, 1)).sum(1).mean()

class Encoder(nn.Module):
    # input (B,128) = [img, mask] -> 2x8x8; conv stack, stride-2 to 4x4, then linear head
    def __init__(self, c1=24, c2=48, h=256):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(2, c1, 3, padding=1), nn.GELU(),
            nn.Conv2d(c1, c2, 3, padding=1), nn.GELU(),
            nn.Conv2d(c2, c2, 3, stride=2, padding=1), nn.GELU())
        self.head = nn.Sequential(nn.Linear(c2 * 16, h), nn.GELU(), nn.Linear(h, EMB_DIM))
    def forward(self, v):
        B = v.shape[0]
        return self.head(self.conv(v.view(B, 2, 8, 8)).reshape(B, -1))

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    t0 = time.time()
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); bn = nn.BatchNorm1d(EMB_DIM, affine=False)
    pred = nn.Sequential(nn.Linear(EMB_DIM, 128), nn.GELU(), nn.Linear(128, EMB_DIM))
    NPROTO = 40; protos = nn.Linear(EMB_DIM, NPROTO, bias=False)
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()) + list(protos.parameters()), lr=1.5e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X.astype(np.float32)); N = len(Xt); bank = shifted_bank(Xt)
    temp = 0.1; budget = time_budget_s * 0.82; steps = 0
    while True:
        frac = (time.time() - t0) / budget
        if frac >= 1: break
        set_lr(opt, 1.5e-3, frac)
        with torch.no_grad(): protos.weight.copy_(F.normalize(protos.weight, dim=1))
        idx = torch.randint(0, N, (192,), generator=gen)
        ra = bn(enc(make_view(bank, idx, gen))); za = F.normalize(ra, dim=1)
        rb = bn(enc(make_view(bank, idx, gen))); zb = F.normalize(rb, dim=1)
        pa, pb = F.normalize(pred(za), dim=1), F.normalize(pred(zb), dim=1)
        qa, qb = sinkhorn(protos(za).detach()), sinkhorn(protos(zb).detach())
        loss_code = xent(qb, protos(pa) / temp) + xent(qa, protos(pb) / temp)
        loss_lat = (2 - 2 * (pa * zb.detach()).sum(1)).mean() + (2 - 2 * (pb * za.detach()).sum(1)).mean()
        loss_direct = xent(qb, protos(za) / temp) + xent(qa, protos(zb) / temp)
        loss = loss_code + 0.3 * loss_lat + 0.5 * loss_direct + 0.1 * (sigreg(ra) + sigreg(rb)) / 2
        opt.zero_grad(); loss.backward(); opt.step(); steps += 1
    enc.eval(); bn.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32))
            sb = shifted_bank(x)                                   # (9, M, 64)
            zs = torch.stack([F.normalize(bn(enc(full_view(sb[k]))), dim=1) for k in range(9)])
            # weight the unshifted view more: borders lose ink under a shift
            w = torch.ones(9, 1, 1); w[4] = 3.0
            z = (zs * w).sum(0) / w.sum()
            return (F.normalize(z, dim=1) * 4.0).numpy()
    return encode
