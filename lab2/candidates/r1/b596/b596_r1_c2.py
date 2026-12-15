# IDEA: Assumption questioned: that the prediction target must be another view of the SAME image. Borrowing kin selection from population biology, each masked view also predicts the latent of a view of one of its nearest neighbours in the current learned embedding space, so features shared across related individuals (class-level) are selected over instance detail.
# TAGS: objective, views, data-use, target-encoder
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

def make_view(x, lo=4, hi=4):
    # x: (B, 64). Per-sample random shift by up to 1 pixel, then drop between lo and hi of the 16 2x2 patches.
    B = x.shape[0]
    p = F.pad(x.view(B, 1, 8, 8), (1, 1, 1, 1))
    allv = torch.stack([p[:, :, dy:dy + 8, dx:dx + 8] for dy in range(3) for dx in range(3)], 0)  # (9,B,1,8,8)
    img = allv[torch.randint(0, 9, (B,)), torch.arange(B)]
    rank = torch.rand(B, 16).argsort(1).argsort(1)
    ndrop = torch.randint(lo, hi + 1, (B, 1))
    keep = (rank >= ndrop).float()
    mask = keep.view(B, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3)
    img = img * mask
    return torch.cat([img.reshape(B, 64), mask.reshape(B, 64)], 1)

def clean_view(x):
    return torch.cat([x, torch.ones_like(x)], 1)

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
    def forward(self, v): return self.net(v)

def _setup(seed):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    enc = Encoder(); pred = nn.Sequential(nn.Linear(EMB_DIM, 64), nn.GELU(), nn.Linear(64, EMB_DIM))
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=1e-3, weight_decay=1e-4)
    return enc, pred, opt

def _set_lr(opt, frac, base=1e-3):
    # time-based cosine decay, so the schedule fits whatever the budget allows
    lr = base * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(frac, 1.0))))
    for g in opt.param_groups: g['lr'] = lr

def _finish(enc):
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(np.asarray(Xnp).astype(np.float32))
            return enc(clean_view(x)).numpy()
    return encode

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    enc, pred, opt = _setup(seed)
    Xt = torch.from_numpy(X.astype(np.float32)); N = len(Xt); lam = 0.05; KNN = 4
    t0 = time.time(); T = time_budget_s * 0.8; steps = 0; nn_idx = None
    while True:
        el = time.time() - t0
        if el >= T: break
        frac = el / T
        _set_lr(opt, frac)
        if frac > 0.2 and (nn_idx is None or steps % 100 == 0):
            # refresh the kin table: nearest neighbours of every training image in the learned latent space
            with torch.no_grad():
                Z = F.normalize(enc(clean_view(Xt)), dim=1)
                S = Z @ Z.T; S.fill_diagonal_(-2.0)
                nn_idx = S.topk(KNN, dim=1).indices
        idx = torch.randint(0, N, (256,))
        tgt = idx
        if nn_idx is not None:
            p_kin = 0.6 * min(1.0, (frac - 0.2) / 0.2)            # ramp in neighbour targets
            pick = nn_idx[idx, torch.randint(0, KNN, (256,))]
            tgt = torch.where(torch.rand(256) < p_kin, pick, idx)
        b = Xt[idx]
        za = enc(make_view(b, lo=2, hi=6))
        zb = enc(make_view(Xt[tgt], lo=0, hi=4))                 # view of self or of a latent-space neighbour
        zc = enc(clean_view(b))                                   # keep the clean input in distribution
        loss_pred = F.mse_loss(pred(za), zb) + 0.5 * F.mse_loss(pred(za), zc)
        loss = (1 - lam) * loss_pred + lam * (sigreg(za) + sigreg(zb) + sigreg(zc)) / 3
        opt.zero_grad(); loss.backward(); opt.step(); steps += 1
    return _finish(enc)
