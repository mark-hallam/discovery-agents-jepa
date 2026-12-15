# IDEA: Borrow label propagation (Zhou et al. 2004, graph diffusion) and apply it to the embeddings themselves: periodically embed all 1300 clean images, build a weighted kNN graph and diffuse the embeddings over it (P = alpha*S*P + (1-alpha)*Z); masked contexts must predict both their clean embedding and this manifold-smoothed target, so whole same-digit clusters contract, which is what a 10-shot linear probe needs.
# TAGS: target-encoder, data-use, objective
import time, math, numpy as np, torch, torch.nn as nn, torch.nn.functional as F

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

def all_shifts(x):
    # (9, B, 64): every shift by up to 1 pixel (zero padded); index 4 is the identity
    B = x.shape[0]
    img = F.pad(x.view(B, 8, 8), (1, 1, 1, 1))
    return torch.stack([img[:, dy:dy + 8, dx:dx + 8].reshape(B, 64) for dy in range(3) for dx in range(3)], 0)

def shift(x, gen):
    B = x.shape[0]
    return all_shifts(x)[torch.randint(0, 9, (B,), generator=gen), torch.arange(B)]

def masked_view(x, gen, lo=3, hi=7):
    # random shift, then drop between lo and hi of 16 2x2 patches per sample; returns (B,128) = [masked image, mask]
    B = x.shape[0]
    n_drop = torch.randint(lo, hi + 1, (B,), generator=gen)
    rank = torch.rand(B, 16, generator=gen).argsort(1).argsort(1)
    keep = (rank >= n_drop[:, None]).float()
    mask = keep.view(B, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3).reshape(B, 64)
    return torch.cat([shift(x, gen) * mask, mask], 1)

def full(x): return torch.cat([x, torch.ones_like(x)], 1)

def set_lr(opt, base, frac):
    lr = base * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(1.0, frac))))
    for g in opt.param_groups: g['lr'] = lr

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
    def forward(self, v): return self.net(v)

def propagate(enc, Xt, k=10, alpha=0.8, iters=12):
    # label propagation on the latent kNN graph; returns (N,16) diffused targets rescaled to the embedding statistics
    with torch.no_grad():
        Z = enc(full(Xt)); N = len(Z)
        Zs = (Z - Z.mean(0)) / (Z.std(0) + 1e-6)
        d = torch.cdist(Zs, Zs); d.fill_diagonal_(float('inf'))
        dk, ik = d.topk(k, largest=False)
        sig = dk[:, -1:].clamp_min(1e-6)                                  # self-tuning bandwidth
        w = torch.exp(-(dk ** 2) / (sig * sig[ik].squeeze(-1)))
        W = torch.zeros(N, N); W[torch.arange(N)[:, None], ik] = w
        W = 0.5 * (W + W.t())
        dg = W.sum(1).clamp_min(1e-8).rsqrt()
        S = dg[:, None] * W * dg[None, :]
        P = Z.clone()
        for _ in range(iters): P = alpha * (S @ P) + (1 - alpha) * Z
        P = (P - P.mean(0)) / (P.std(0) + 1e-6) * Z.std(0) + Z.mean(0)    # undo the shrinkage of diffusion
        return P

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); pred = nn.Sequential(nn.Linear(EMB_DIM, 64), nn.GELU(), nn.Linear(64, EMB_DIM))
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=2e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X); lam = 0.05; t0 = time.time(); T = time_budget_s * 0.8; B = 256; K = 2
    P = None; last = -1.0; warm = 0.3
    while True:
        el = time.time() - t0
        if el >= T: break
        frac = el / T; set_lr(opt, 2e-3, frac)
        if frac > warm and (P is None or frac - last > 0.06):
            P = propagate(enc, Xt); last = frac
        idx = torch.randint(0, len(Xt), (B,), generator=gen)
        b = Xt[idx]
        zt = enc(full(b))                                                 # clean target (live)
        zc = enc(torch.cat([masked_view(b, gen) for _ in range(K)], 0))
        pc = pred(zc)
        loss_pred = F.mse_loss(pc, zt.repeat(K, 1))
        if P is not None:
            beta = min(1.0, (frac - warm) / 0.2) * 0.7
            pt = P[idx].repeat(K, 1)
            loss_pred = (1 - beta) * loss_pred + beta * (F.mse_loss(pc, pt) + 0.5 * F.mse_loss(zt, P[idx]))
        loss = (1 - lam) * loss_pred + lam * (sigreg(zt) + 0.5 * sigreg(zc))
        opt.zero_grad(); loss.backward(); opt.step()
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            return enc(full(torch.from_numpy(Xnp.astype(np.float32)))).numpy()
    return encode
