# IDEA: Question the assumption that each image's prediction target is computed from that image alone within a random batch. Every 15 steps the clean images of the WHOLE dataset are embedded and transported to prototypes by one global Sinkhorn (dataset-level equipartition, not batch-level), then the codes are smoothed by heat diffusion on the latent kNN graph (spectral clustering / label propagation); masked views must predict a mix of the other view's code and this graph-diffused code, pulling same-digit manifolds into shared clusters for the 10-shot probe.
# TAGS: objective, data-use, regularizer, predictor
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

@torch.no_grad()
def global_codes(enc, protos, Xt, k=10, alpha=0.5, n_diff=2):
    enc.eval()
    Z = F.normalize(enc(full_view(Xt)), dim=1)            # (N, 16) clean latents
    enc.train()
    Q = sinkhorn(protos(Z), eps=0.05, iters=5)             # global equal-mass transport plan
    S = Z @ Z.T; S.fill_diagonal_(-2)
    vals, nn_idx = S.topk(k, dim=1)
    W = torch.softmax(vals / 0.1, dim=1)                   # row-stochastic kNN heat kernel
    for _ in range(n_diff):
        Q = (1 - alpha) * Q + alpha * (W.unsqueeze(-1) * Q[nn_idx]).sum(1)
    return Q / Q.sum(1, keepdim=True)

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    t0 = time.time()
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder()
    pred = nn.Sequential(nn.Linear(EMB_DIM, 128), nn.GELU(), nn.Linear(128, EMB_DIM))
    NPROTO = 40; protos = nn.Linear(EMB_DIM, NPROTO, bias=False)
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()) + list(protos.parameters()), lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X.astype(np.float32)); N = len(Xt); bank = shifted_bank(Xt)
    temp = 0.1; budget = time_budget_s * 0.8; steps = 0; G = None
    while True:
        frac = (time.time() - t0) / budget
        if frac >= 1: break
        set_lr(opt, 1e-3, frac)
        with torch.no_grad(): protos.weight.copy_(F.normalize(protos.weight, dim=1))
        if frac > 0.2 and steps % 15 == 0:
            G = global_codes(enc, protos, Xt)
        idx = torch.randint(0, N, (256,), generator=gen)
        ra = enc(make_view(bank, idx, gen)); za = F.normalize(ra, dim=1)
        rb = enc(make_view(bank, idx, gen)); zb = F.normalize(rb, dim=1)
        pa, pb = F.normalize(pred(za), dim=1), F.normalize(pred(zb), dim=1)
        qa, qb = sinkhorn(protos(za).detach()), sinkhorn(protos(zb).detach())
        if G is not None:
            beta = min(0.5, (frac - 0.2) * 2.0)                 # ramp in the graph-diffused global code
            g = G[idx]; qa = (1 - beta) * qa + beta * g; qb = (1 - beta) * qb + beta * g
        loss_code = -(qb * F.log_softmax(protos(pa) / temp, 1)).sum(1).mean() - (qa * F.log_softmax(protos(pb) / temp, 1)).sum(1).mean()
        loss_lat = (2 - 2 * (pa * zb.detach()).sum(1)).mean() + (2 - 2 * (pb * za.detach()).sum(1)).mean()
        loss_direct = -(qb * F.log_softmax(protos(za) / temp, 1)).sum(1).mean() - (qa * F.log_softmax(protos(zb) / temp, 1)).sum(1).mean()
        loss = loss_code + 0.3 * loss_lat + 0.5 * loss_direct + 0.1 * (sigreg(ra) + sigreg(rb)) / 2
        opt.zero_grad(); loss.backward(); opt.step(); steps += 1
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32))
            return (F.normalize(enc(full_view(x)), dim=1) * 4.0).numpy()
    return encode
