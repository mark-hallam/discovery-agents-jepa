# IDEA: Question the assumption that the encoder should be a deep nonlinear MLP: with 1,300 images and a 16-d linear probe, the encoder is a linear map plus a ReZero-gated residual MLP (gate starts at 0.1), so JEPA first finds the linearly cross-view-predictable (CCA-like, shift/mask-robust) directions and adds nonlinearity only where it pays. Training is the best round-1 recipe (mean-shift kNN EMA targets).
# TAGS: architecture, target-encoder, objective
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

def make_view(x, gen, max_drop=6, shift=True):
    # Vectorised: per-sample shift by up to 1 pixel, then drop 0..max_drop of 16 2x2 patches (per sample).
    B = x.shape[0]
    img = x.view(B, 8, 8)
    if shift:
        pad = F.pad(img, (1, 1, 1, 1))
        dy = torch.randint(0, 3, (B,), generator=gen); dx = torch.randint(0, 3, (B,), generator=gen)
        ar = torch.arange(8)
        ys = (dy[:, None] + ar)[:, :, None]; xs = (dx[:, None] + ar)[:, None, :]
        img = pad[torch.arange(B)[:, None, None], ys, xs]
    rank = torch.rand(B, 16, generator=gen).argsort(1).argsort(1)
    n_drop = torch.randint(0, max_drop + 1, (B, 1), generator=gen)
    keep = (rank >= n_drop).float()
    mask = keep.view(B, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3).view(B, 8, 8)
    img = img * mask
    return torch.cat([img.reshape(B, 64), mask.reshape(B, 64)], 1)

def clean_view(x):
    return torch.cat([x, torch.ones_like(x)], 1)

def set_lr(opt, frac, base=2e-3, warm=0.03):
    lr = base * frac / warm if frac < warm else base * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(1.0, (frac - warm) / (1 - warm)))))
    for g in opt.param_groups: g['lr'] = lr

import copy

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = nn.Linear(128, EMB_DIM)
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
        self.alpha = nn.Parameter(torch.tensor(0.1))
    def forward(self, v): return self.lin(v) + self.alpha * self.net(v)

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); pred = nn.Sequential(nn.Linear(EMB_DIM, 64), nn.GELU(), nn.Linear(64, EMB_DIM))
    tgt = copy.deepcopy(enc)
    for p in tgt.parameters(): p.requires_grad_(False)
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=2e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X.astype(np.float32)); N = len(Xt); Xc = clean_view(Xt)
    lam = 0.05; t0 = time.time(); T = time_budget_s * 0.85; step = 0; K = 5; nn_idx = None; bank = None
    while True:
        frac = (time.time() - t0) / T
        if frac >= 1: break
        set_lr(opt, frac)
        if step % 25 == 0:
            with torch.no_grad():
                bank = tgt(Xc)                                  # (N,16) EMA-target embeddings of all clean images
                if frac > 0.15:                                 # warm-up: self-target only until the latent space means something
                    zb_ = (bank - bank.mean(0)) / (bank.std(0) + 1e-6)
                    k = min(K, N)
                    nn_idx = torch.cdist(zb_, zb_).topk(k, largest=False).indices   # includes self
        idx = torch.randint(0, N, (256,), generator=gen)
        b = Xt[idx]
        with torch.no_grad():
            if nn_idx is None: target = bank[idx]
            else:
                w_self = 0.5                                    # half self, half neighbours: mean-shift step toward local mode
                target = w_self * bank[idx] + (1 - w_self) * bank[nn_idx[idx][:, 1:]].mean(1) if nn_idx.shape[1] > 1 else bank[idx]
        za, zb = enc(make_view(b, gen)), enc(make_view(b, gen))
        loss_pred = F.mse_loss(pred(za), target) + F.mse_loss(pred(zb), target) + 0.5 * (F.mse_loss(pred(za), zb.detach()) + F.mse_loss(pred(zb), za.detach()))
        loss = (1 - lam) * loss_pred + lam * (sigreg(za) + sigreg(zb)) / 2
        opt.zero_grad(); loss.backward(); opt.step(); step += 1
        with torch.no_grad():
            m = 0.98
            for pt, po in zip(tgt.parameters(), enc.parameters()): pt.mul_(m).add_(po, alpha=1 - m)
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32))
            return enc(clean_view(x)).numpy()
    return encode
