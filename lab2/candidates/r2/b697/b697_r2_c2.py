# IDEA: Borrow label propagation from graph-based semi-supervised learning, applied to Sinkhorn codes instead of points: each view must predict the optimal-transport prototype code of the other view after that code's scores are smoothed over the image's k nearest neighbours in a memory bank of clean-image latents (one diffusion step on the latent kNN graph), so whole neighbourhoods, not single images, are assigned to a prototype and same-class images pool into one cluster for the 10-shot probe.
# TAGS: data-use, objective, predictor, regularizer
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
    def forward(self, v): return self.net(v)

@torch.no_grad()
def refresh_bank(enc, Xt):
    r = enc(full_view(Xt))
    r = (r - r.mean(0)) / (r.std(0) + 1e-5)           # same centring as BatchNorm in train mode
    return F.normalize(r, dim=1)

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    t0 = time.time()
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); bn = nn.BatchNorm1d(EMB_DIM, affine=False)
    pred = nn.Sequential(nn.Linear(EMB_DIM, 128), nn.GELU(), nn.Linear(128, EMB_DIM))
    NPROTO = 40; protos = nn.Linear(EMB_DIM, NPROTO, bias=False)
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()) + list(protos.parameters()), lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X.astype(np.float32)); N = len(Xt); bank = shifted_bank(Xt)
    temp = 0.1; budget = time_budget_s * 0.85; steps = 0; K_NN = 5
    mem = refresh_bank(enc, Xt)
    while True:
        frac = (time.time() - t0) / budget
        if frac >= 1: break
        set_lr(opt, 1e-3, frac)
        with torch.no_grad(): protos.weight.copy_(F.normalize(protos.weight, dim=1))
        if steps % 25 == 0: mem = refresh_bank(enc, Xt)
        idx = torch.randint(0, N, (256,), generator=gen)
        ra = bn(enc(make_view(bank, idx, gen))); za = F.normalize(ra, dim=1)
        rb = bn(enc(make_view(bank, idx, gen))); zb = F.normalize(rb, dim=1)
        pa, pb = F.normalize(pred(za), dim=1), F.normalize(pred(zb), dim=1)
        with torch.no_grad():
            # kNN of each batch image in the clean-latent memory (excluding itself)
            sim = mem[idx] @ mem.T
            sim[torch.arange(len(idx)), idx] = -2
            nb = sim.topk(K_NN, dim=1).indices                  # (B, k)
            s_nb = protos(mem[nb]).mean(1)                       # neighbours' prototype scores
            alpha = 0.5 * min(1.0, max(0.0, (frac - 0.15) / 0.2))   # warm-up: graph is meaningless at init
            sa = (1 - alpha) * protos(za) + alpha * s_nb
            sb = (1 - alpha) * protos(zb) + alpha * s_nb
            qa, qb = sinkhorn(sa), sinkhorn(sb)
            # neighbour latent target, mixed into the latent-regression target the same way
            tb = F.normalize((1 - alpha) * zb + alpha * mem[nb].mean(1), dim=1)
            ta = F.normalize((1 - alpha) * za + alpha * mem[nb].mean(1), dim=1)
        loss_code = xent(qb, protos(pa) / temp) + xent(qa, protos(pb) / temp)
        loss_lat = (2 - 2 * (pa * tb).sum(1)).mean() + (2 - 2 * (pb * ta).sum(1)).mean()
        loss_direct = xent(qb, protos(za) / temp) + xent(qa, protos(zb) / temp)
        loss = loss_code + 0.3 * loss_lat + 0.5 * loss_direct + 0.1 * (sigreg(ra) + sigreg(rb)) / 2
        opt.zero_grad(); loss.backward(); opt.step(); steps += 1
    enc.eval(); bn.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32))
            return (F.normalize(bn(enc(full_view(x))), dim=1) * 4.0).numpy()
    return encode
