# IDEA: Koopman predictor (from dynamical systems: find observables in which the transition is linear). The predictor between views, and between an image and its latent-space kin, is a single linear map (identity-initialised), so the encoder alone must make the cross-view and same-digit relations linear in the 16-d code, exactly the geometry a linear 10-shot probe can exploit; an MLP predictor lets the code stay nonlinearly tangled.
# TAGS: predictor, data-use, objective
import time, math, numpy as np, torch, torch.nn as nn, torch.nn.functional as F

EMB_DIM = 16

def sigreg(z, n_dirs=32, n_t=17):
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

_R = torch.arange(8).view(8, 1).expand(8, 8).reshape(1, 64)
_C = torch.arange(8).view(1, 8).expand(8, 8).reshape(1, 64)

def shift(x, gen):
    # per-sample random shift by up to 1 pixel (zero padded). x: (B,64)
    B = x.shape[0]
    p = F.pad(x.view(B, 1, 8, 8), (1, 1, 1, 1)).reshape(B, 100)
    d = torch.randint(0, 3, (B, 2), generator=gen)
    return p.gather(1, (d[:, :1] + _R) * 10 + d[:, 1:] + _C)

def patch_mask(B, n_drop, gen):
    # (B,64) mask with n_drop (int or (lo,hi)) of the 16 2x2 patches zeroed
    rank = torch.rand(B, 16, generator=gen).argsort(1).argsort(1)
    if isinstance(n_drop, tuple):
        n_drop = torch.randint(n_drop[0], n_drop[1] + 1, (B, 1), generator=gen)
    keep = (rank >= n_drop).float()
    return keep.view(B, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3).reshape(B, 64)

def view(img, mask):
    return torch.cat([img * mask, mask], 1)

def set_lr(opt, base, frac):
    lr = base * min(1.0, frac / 0.03 + 0.02) * (0.5 * (1 + math.cos(math.pi * min(frac, 1.0))) * 0.98 + 0.02)
    for g in opt.param_groups: g['lr'] = lr

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
    def forward(self, v): return self.net(v)

def clean(x):
    return torch.cat([x, torch.ones_like(x)], 1)

def make_encode(enc):
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32))
            return enc(clean(x)).numpy()
    return encode

def mine(enc, Xt, k):
    # k nearest neighbours of every training image in the current (learned) latent space
    with torch.no_grad():
        z = enc(clean(Xt)); z = F.normalize(z - z.mean(0), dim=1)
        s = z @ z.T; s.fill_diagonal_(-2)
        return s.topk(k, 1).indices

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    t0 = time.time()
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); pred = nn.Linear(EMB_DIM, EMB_DIM)
    with torch.no_grad():
        pred.weight.copy_(torch.eye(EMB_DIM) + 0.01 * torch.randn(EMB_DIM, EMB_DIM)); pred.bias.zero_()
    opt = torch.optim.AdamW([{'params': enc.parameters(), 'weight_decay': 1e-4},
                             {'params': pred.parameters(), 'weight_decay': 0.0}], lr=1e-3)
    Xt = torch.from_numpy(X); N = len(Xt); lam = 0.05; T = time_budget_s * 0.82; B = 256
    K = 4; nn_idx = None; next_mine = 0.25; ones = torch.ones(B, 64)
    while True:
        frac = (time.time() - t0) / T
        if frac >= 1: break
        set_lr(opt, 1e-3, frac)
        if frac >= next_mine:
            nn_idx = mine(enc, Xt, K); next_mine += 0.075
        i = torch.randint(0, N, (B,), generator=gen); j = i
        if nn_idx is not None:
            pick = nn_idx[i, torch.randint(0, K, (B,), generator=gen)]
            j = torch.where(torch.rand(B, generator=gen) < 0.6, pick, i)
        va = view(shift(Xt[i], gen), patch_mask(B, 4, gen))
        vb = view(shift(Xt[j], gen), patch_mask(B, 4, gen))
        vc = view(Xt[i], ones)
        z = enc(torch.cat([va, vb, vc])); za, zb, zc = z[:B], z[B:2 * B], z[2 * B:]
        loss_pred = F.mse_loss(pred(za), zb) + F.mse_loss(pred(zb), za) + 0.5 * F.mse_loss(pred(zb), zc)
        loss = (1 - lam) * loss_pred + lam * (sigreg(za) + sigreg(zb) + sigreg(zc)) / 3
        opt.zero_grad(); loss.backward(); opt.step()
    return make_encode(enc)
