# IDEA: Borrow label propagation from semi-supervised graph learning: after a warm-up of ordinary view-to-view prediction, each view also predicts the latent of a mutual nearest neighbour IMAGE (found in the current learned embedding of all 1,300 images), so prediction pulls same-class images together, which is what a 10-label probe needs.
# TAGS: data-use, objective, views, optimisation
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
    # x: (B, 64). Per-sample random shift by up to 1 pixel, then drop n_drop of 16 2x2 patches (vectorised).
    B = x.shape[0]
    img = x.view(B, 8, 8)
    if shift:
        img = F.pad(img, (1, 1, 1, 1))
        d = torch.randint(0, 3, (B, 2), generator=gen)
        ry = d[:, 0:1] + _AR; rx = d[:, 1:2] + _AR
        img = img[torch.arange(B)[:, None, None], ry[:, :, None], rx[:, None, :]]
    if n_drop > 0:
        rank = torch.rand(B, 16, generator=gen).argsort(1).argsort(1)
        keep = (rank >= n_drop).float()
    else:
        keep = torch.ones(B, 16)
    mask = keep.view(B, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3).view(B, 8, 8)
    img = img * mask
    return torch.cat([img.reshape(B, 64), mask.reshape(B, 64)], 1)

def clean_view(x):
    return torch.cat([x, torch.ones_like(x)], 1)

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
    def forward(self, v): return self.net(v)

def set_lr(opt, base, prog, warm=0.05):
    lr = base * (prog / warm if prog < warm else 0.5 * (1 + math.cos(math.pi * min(1.0, (prog - warm) / (1 - warm)))) * 0.98 + 0.02)
    for g in opt.param_groups: g['lr'] = lr

def make_encode(enc):
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(np.asarray(Xnp).astype(np.float32))
            return enc(clean_view(x)).numpy()
    return encode

def neighbour_table(enc, Xt, k=4):
    # mutual k-NN in the current learned latent space; falls back to self where no mutual neighbour exists
    with torch.no_grad():
        z = enc(clean_view(Xt)); z = F.normalize(z - z.mean(0), dim=1)
        s = z @ z.T; s.fill_diagonal_(-2)
        nn_idx = s.topk(k, dim=1).indices                         # (N, k)
        N = len(Xt)
        A = torch.zeros(N, N, dtype=torch.bool); A[torch.arange(N)[:, None], nn_idx] = True
        mutual = A[nn_idx, torch.arange(N)[:, None]]              # is i among neighbours of nn_idx[i, j]?
        self_idx = torch.arange(N)[:, None].expand(N, k)
        return torch.where(mutual, nn_idx, self_idx)

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); pred = nn.Sequential(nn.Linear(EMB_DIM, 64), nn.GELU(), nn.Linear(64, EMB_DIM))
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(np.asarray(X, dtype=np.float32)); lam = 0.05; t0 = time.time(); T = time_budget_s * 0.85
    B = 256; table = None; next_refresh = 0.30; k = table_k = 4
    while True:
        prog = (time.time() - t0) / T
        if prog >= 1: break
        set_lr(opt, 1e-3, prog)
        if prog >= next_refresh:                                   # refresh neighbour graph ~10 times
            table = neighbour_table(enc, Xt, table_k); next_refresh = prog + 0.06
        idx = torch.randint(0, len(Xt), (B,), generator=gen)
        b = Xt[idx]
        za, zb = enc(make_view(b, gen)), enc(make_view(b, gen))
        loss_pred = F.mse_loss(pred(za), zb) + F.mse_loss(pred(zb), za)
        reg = (sigreg(za) + sigreg(zb)) / 2
        if table is not None:
            j = table[idx, torch.randint(0, k, (B,), generator=gen)]
            zn = enc(make_view(Xt[j], gen))                        # latent of a neighbour image's view
            w = min(1.0, (prog - 0.30) / 0.2)                      # ramp the neighbour term in
            loss_pred = loss_pred + w * (F.mse_loss(pred(za), zn.detach()) + F.mse_loss(pred(zn), za.detach()))
            reg = (2 * reg + sigreg(zn)) / 3
        loss = (1 - lam) * loss_pred + lam * reg
        opt.zero_grad(); loss.backward(); opt.step()
    return make_encode(enc)
