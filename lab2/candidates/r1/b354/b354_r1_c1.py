# IDEA: Neighbour-target JEPA. Everyone assumes the target must be another augmentation of the SAME image; here the predictor also predicts the latent of a different image, a shift-tolerant (tangent-distance style, from classic digit recognition) pixel nearest neighbour, so invariance extends across writers, not just across masks. Own-view prediction and SIGReg are kept.
# TAGS: views, data-use, objective, optimisation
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
    # x: (B,64) -> (9, B, 64): every shift by up to 1 pixel (index 4 is the identity)
    B = x.shape[0]
    img = F.pad(x.view(B, 1, 8, 8), (1, 1, 1, 1))
    return torch.stack([img[:, 0, dy:dy + 8, dx:dx + 8].reshape(B, 64) for dy in range(3) for dx in range(3)], 0)

def make_view(x, gen, n_drop=4):
    # Vectorised: per-sample random shift by up to 1 pixel, then drop n_drop of 16 2x2 patches.
    B = x.shape[0]
    sh = all_shifts(x)
    k = torch.randint(0, 9, (B,), generator=gen)
    img = sh[k, torch.arange(B)]
    order = torch.rand(B, 16, generator=gen).argsort(1)
    keep = (order >= n_drop).float()
    mask = keep.view(B, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3).reshape(B, 64)
    return torch.cat([img * mask, mask], 1)

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
    def forward(self, v): return self.net(v)

def set_lr(opt, frac, base=1e-3):
    # time-based schedule: short warmup, cosine decay over the wall-clock budget
    lr = base * min(1.0, frac / 0.03 + 0.05) * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(frac, 1.0))))
    for g in opt.param_groups: g['lr'] = lr

def neighbour_table(Xt, k=4):
    # Shift-tolerant nearest neighbours: distance = min over the 9 one-pixel shifts of squared pixel distance.
    # Used only to choose which image supplies the prediction target; it is never an embedding.
    with torch.no_grad():
        sh = all_shifts(Xt)                                   # (9, N, 64)
        n2 = (Xt ** 2).sum(1)
        best = torch.full((len(Xt), len(Xt)), float('inf'))
        for s in range(9):
            d = n2[:, None] + (sh[s] ** 2).sum(1)[None, :] - 2 * Xt @ sh[s].T
            best = torch.minimum(best, d)
        best = torch.minimum(best, best.T)
        best.fill_diagonal_(float('inf'))
        return best.topk(k, dim=1, largest=False).indices     # (N, k)

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    t0 = time.time()
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); pred = nn.Sequential(nn.Linear(EMB_DIM, 64), nn.GELU(), nn.Linear(64, EMB_DIM))
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(np.asarray(X, dtype=np.float32)); lam = 0.05; alpha = 1.0
    nn_idx = neighbour_table(Xt, k=4)
    budget = time_budget_s * 0.85; steps = 0
    while True:
        el = time.time() - t0
        if el >= budget or steps >= 20000: break
        set_lr(opt, el / budget)
        i = torch.randint(0, len(Xt), (256,), generator=gen)
        j = nn_idx[i, torch.randint(0, nn_idx.shape[1], (256,), generator=gen)]
        b = Xt[i]
        za, zb, zn = enc(make_view(b, gen)), enc(make_view(b, gen)), enc(make_view(Xt[j], gen))
        loss_self = F.mse_loss(pred(za), zb) + F.mse_loss(pred(zb), za)
        loss_nb = F.mse_loss(pred(za), zn) + F.mse_loss(pred(zn), za)
        # neighbour term ramps in so early training is plain JEPA
        a = alpha * min(1.0, el / (0.15 * budget))
        loss = (1 - lam) * (loss_self + a * loss_nb) / (1 + a) + lam * (sigreg(za) + sigreg(zb) + sigreg(zn)) / 3
        opt.zero_grad(); loss.backward(); opt.step(); steps += 1
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(np.asarray(Xnp).astype(np.float32))
            v = torch.cat([x, torch.ones_like(x)], 1)
            return enc(v).numpy()
    return encode
