# IDEA: Optimal-transport targets. Instead of a fixed kNN graph, each step an entropic, BALANCED transport plan (Sinkhorn) maps the batch's predicted latents onto the clean latents of a random 640-image slice of the pool (self excluded); the target is half the image's own clean latent and half its barycentric projection under the plan. Balanced marginals stop hub images and big clusters from absorbing everything (the failure of plain kNN targets) and the soft plan is a low-noise, always-fresh "same digit, other writer" target.
# TAGS: objective, data-use, other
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

_AR = torch.arange(8)

def make_view(x, gen, n_drop=4, shift=True):
    # x: (B,64). Per-sample shift by up to 1 pixel, then drop n_drop (int or (lo,hi)) of 16 2x2 patches.
    B = x.shape[0]
    img = F.pad(x.view(B, 8, 8), (1, 1, 1, 1))
    if shift:
        dy = torch.randint(0, 3, (B,), generator=gen); dx = torch.randint(0, 3, (B,), generator=gen)
    else:
        dy = torch.ones(B, dtype=torch.long); dx = torch.ones(B, dtype=torch.long)
    rows = (dy[:, None] + _AR)[:, :, None]; cols = (dx[:, None] + _AR)[:, None, :]
    img = img[torch.arange(B)[:, None, None], rows, cols]
    rank = torch.rand(B, 16, generator=gen).argsort(1).argsort(1)
    nd = torch.randint(n_drop[0], n_drop[1] + 1, (B, 1), generator=gen) if isinstance(n_drop, tuple) else n_drop
    keep = (rank >= nd).float()
    mask = keep.view(B, 4, 4).repeat_interleave(2, 1).repeat_interleave(2, 2)
    return torch.cat([(img * mask).reshape(B, 64), mask.reshape(B, 64)], 1)

def clean_view(x):
    return torch.cat([x, torch.ones_like(x)], 1)

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
    def forward(self, v): return self.net(v)

def set_lr(opt, frac, base=1e-3):
    # short warm-up then cosine decay on the wall-clock fraction
    lr = base * min(1.0, frac / 0.03 + 0.05) * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(frac, 1.0))))
    for g in opt.param_groups: g['lr'] = lr

def finish(enc):
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32))
            return enc(clean_view(x)).numpy()
    return encode

def sinkhorn_plan(C, eps, iters=20):
    # entropic OT between uniform marginals on rows (batch) and columns (pool); log-domain, returns row-normalised plan
    B, N = C.shape
    K = (-C / eps).double()                                   # float64: exp underflow is slow in float32
    K = (K - K.max(1, keepdim=True).values).clamp_min(-600.0)  # row shift is absorbed by u
    log_a = torch.full((B, 1), -math.log(B)); log_b = torch.full((1, N), -math.log(N))
    log_a, log_b = log_a.double(), log_b.double()
    u = torch.zeros(B, 1, dtype=torch.float64); v = torch.zeros(1, N, dtype=torch.float64)
    for _ in range(iters):
        u = log_a - torch.logsumexp(K + v, 1, keepdim=True)
        v = log_b - torch.logsumexp(K + u, 0, keepdim=True)
    Pl = K + u + v
    return torch.softmax(Pl, 1).float()   # each row: a distribution over pool images

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    t0 = time.time()
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); pred = nn.Sequential(nn.Linear(EMB_DIM, 64), nn.GELU(), nn.Linear(64, EMB_DIM))
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X); N = len(Xt); lam = 0.05; T = time_budget_s * 0.82; B = 256
    Xc = clean_view(Xt); WARM = 0.2; ar = torch.arange(B); step = 0; M = 640
    while True:
        frac = (time.time() - t0) / T
        if frac >= 1.0: break
        set_lr(opt, frac)
        if step % 3 == 0:                                    # memory bank of clean latents of the whole pool
            with torch.no_grad(): bank = enc(Xc)
        idx = torch.randint(0, N, (B,), generator=gen)
        z = enc(torch.cat([make_view(Xt[idx], gen, n_drop=(4, 9)), Xc[idx]])); zc, zt = z[:B], z[B:]
        p = pred(zc)
        tgt = zt
        if frac >= WARM:
            with torch.no_grad():
                sub = torch.randperm(N, generator=gen)[:M]   # transport onto a random 640-image slice of the pool
                Zs = bank[sub]; mu, sd = bank.mean(0), bank.std(0) + 1e-6
                C = torch.cdist((p.detach() - mu) / sd, (Zs - mu) / sd) ** 2
                C[idx.unsqueeze(1) == sub.unsqueeze(0)] = 1e6   # never transport onto itself
                srt = C.topk(10, 1, largest=False).values
                eps = (0.15 * (srt[:, 9] - srt[:, 0])).median().clamp_min(1e-3)
                Pl = sinkhorn_plan(C, eps)
            w = min(0.5, 0.5 * (frac - WARM) / 0.15)         # ramp the transport target in
            tgt = (1 - w) * zt + w * (Pl @ Zs)
        loss_pred = F.mse_loss(p, tgt) + 0.3 * F.mse_loss(zt, tgt.detach()) * (frac >= WARM)
        loss = (1 - lam) * loss_pred + lam * (0.75 * sigreg(zt) + 0.25 * sigreg(zc, n_dirs=16))
        opt.zero_grad(); loss.backward(); opt.step(); step += 1
    return finish(enc)
