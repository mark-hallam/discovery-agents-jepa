# IDEA: Merge the two best round-1 ideas: the prediction target is the Sinkhorn (equal-mass optimal-transport) prototype code of the CLEAN, unshifted image as seen by an EMA teacher, which is exactly the input encode() sees; masked/shifted online views of two difficulties must predict that code and the teacher latent. Removes the train/test mismatch and gives low-variance, cluster-shaped targets for the 10-shot probe; the EMA teacher is returned.
# TAGS: target-encoder, objective, predictor, regularizer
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
    def __init__(self, h=384):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, h), nn.GELU(), nn.Linear(h, h), nn.GELU(), nn.Linear(h, EMB_DIM))
        self.bn = nn.BatchNorm1d(EMB_DIM, affine=False)
    def forward(self, v): return self.bn(self.net(v))

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    t0 = time.time()
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); tgt = copy.deepcopy(enc)
    for p in tgt.parameters(): p.requires_grad_(False)
    pred = nn.Sequential(nn.Linear(EMB_DIM, 128), nn.GELU(), nn.Linear(128, EMB_DIM))
    NPROTO = 40; protos = nn.Linear(EMB_DIM, NPROTO, bias=False)
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()) + list(protos.parameters()), lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X.astype(np.float32)); N = len(Xt); bank = shifted_bank(Xt)
    temp = 0.1; budget = time_budget_s * 0.85; steps = 0
    while True:
        frac = (time.time() - t0) / budget
        if frac >= 1: break
        set_lr(opt, 1e-3, frac)
        with torch.no_grad(): protos.weight.copy_(F.normalize(protos.weight, dim=1))
        idx = torch.randint(0, N, (256,), generator=gen)
        xc = full_view(Xt[idx])
        ra = enc(make_view(bank, idx, gen, 4)); za = F.normalize(ra, dim=1)
        rb = enc(make_view(bank, idx, gen, 7)); zb = F.normalize(rb, dim=1)
        rc = enc(xc); zc = F.normalize(rc, dim=1)
        with torch.no_grad():
            zt = F.normalize(tgt(xc), dim=1)
            qt = sinkhorn(protos(zt))                  # equal-mass code of the clean image (teacher)
            qa, qb = sinkhorn(protos(za)), sinkhorn(protos(zb))
        pa, pb = F.normalize(pred(za), dim=1), F.normalize(pred(zb), dim=1)
        # main JEPA signal: masked views predict the clean teacher's code and latent
        loss_code = xent(qt, protos(pa) / temp) + xent(qt, protos(pb) / temp)
        loss_lat = (2 - 2 * (pa * zt).sum(1)).mean() + (2 - 2 * (pb * zt).sum(1)).mean()
        # round-1 swapped view-to-view prediction kept at lower weight
        loss_swap = xent(qb, protos(pa) / temp) + xent(qa, protos(pb) / temp)
        # online clean latent tied to the same codes so prototypes stay attached to clean inputs
        loss_direct = xent(qt, protos(zc) / temp) + 0.5 * (xent(qt, protos(za) / temp) + xent(qt, protos(zb) / temp))
        reg = (sigreg(ra) + sigreg(rb) + sigreg(rc)) / 3
        loss = loss_code + 0.3 * loss_lat + 0.5 * loss_swap + 0.5 * loss_direct + 0.1 * reg
        opt.zero_grad(); loss.backward(); opt.step(); steps += 1
        m = 0.95 + 0.045 * min(1.0, frac * 1.5)       # EMA momentum 0.95 -> 0.995 over wall clock
        with torch.no_grad():
            for pt_, po in zip(tgt.parameters(), enc.parameters()): pt_.mul_(m).add_(po, alpha=1 - m)
            for bt, bo in zip(tgt.buffers(), enc.buffers()):
                if bt.dtype.is_floating_point: bt.mul_(m).add_(bo, alpha=1 - m)
    tgt.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32))
            return (F.normalize(tgt(full_view(x)), dim=1) * 4.0).numpy()
    return encode
