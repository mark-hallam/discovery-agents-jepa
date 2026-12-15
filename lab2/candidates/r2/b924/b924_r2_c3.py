# IDEA: Question the assumption that the predictor's output should match the target latent as a point (or a learned-prototype code). Borrow the neighbour-distribution matching of t-SNE/UMAP: the dataset itself is the prototype set (a bank of clean EMA-teacher latents of all 1,300 images), and the masked view's predicted latent must reproduce the teacher's sharp softmax similarity profile over that bank (self excluded), plus a light point-prediction term; this transfers neighbourhood structure, which is what a 10-shot probe needs.
# TAGS: objective, target-encoder, data-use, predictor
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
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X.astype(np.float32)); N = len(Xt); bank = shifted_bank(Xt); clean_all = full_view(Xt)
    tau_t, tau_s = 0.04, 0.1; budget = time_budget_s * 0.8; steps = 0; M = None
    while True:
        frac = (time.time() - t0) / budget
        if frac >= 1: break
        set_lr(opt, 1e-3, frac)
        if steps % 10 == 0:
            with torch.no_grad():
                tgt.eval(); M = F.normalize(tgt(clean_all), dim=1); tgt.train()   # bank of clean teacher latents
        idx = torch.randint(0, N, (256,), generator=gen)
        ra = enc(make_view(bank, idx, gen, 4)); rb = enc(make_view(bank, idx, gen, 7)); rc = enc(full_view(Xt[idx]))
        za, zb = F.normalize(ra, dim=1), F.normalize(rb, dim=1)
        with torch.no_grad():
            zt = M[idx]
            st = zt @ M.T; st[torch.arange(len(idx)), idx] = -1e4          # exclude self: pure neighbour relation
            pt = torch.softmax(st / tau_t, 1)
        loss_rel = 0.; loss_lat = 0.
        for z in (za, zb):
            p = F.normalize(pred(z), dim=1)
            ss = p @ M.T; ss = ss.index_put((torch.arange(len(idx)), idx), torch.full((len(idx),), -1e4))
            loss_rel = loss_rel - (pt * F.log_softmax(ss / tau_s, 1)).sum(1).mean()
            loss_lat = loss_lat + (2 - 2 * (p * zt).sum(1)).mean()
        loss = loss_rel + 0.5 * loss_lat + 0.1 * (sigreg(ra) + sigreg(rb) + sigreg(rc)) / 3
        opt.zero_grad(); loss.backward(); opt.step(); steps += 1
        ema_update(tgt, enc, 0.98 + 0.018 * min(1.0, frac * 1.5))
    with torch.no_grad():   # recalibrate the teacher's BatchNorm on clean images only (what encode() sees)
        tgt.bn.reset_running_stats(); tgt.bn.momentum = None; tgt.train(); tgt(full_view(Xt))
    tgt.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32))
            return (F.normalize(tgt(full_view(x)), dim=1) * 4.0).numpy()
    return encode
