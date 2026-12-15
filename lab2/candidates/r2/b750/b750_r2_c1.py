# IDEA: Diffusion-map / Laplacian-eigenmap JEPA. A masked, shifted view of image i predicts the one-step lazy random-walk average of CLEAN latents over i's latent-space kNN graph (P @ Z, graph re-mined from the encoder itself after a warm-up), neighbour latents taken from a memory bank of all 1300 clean latents; with SIGReg as the orthogonality constraint this is a learned spectral embedding, whose slow modes are the digit clusters, and the averaged target is far less noisy than predicting a single random neighbour (round-1 best, 0.855).
# TAGS: objective, data-use, views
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

def walk_matrix(Z, k=8):
    # symmetrised kNN graph in standardised latent space -> lazy random-walk matrix (self weight 1)
    with torch.no_grad():
        N = Z.shape[0]
        z = F.normalize((Z - Z.mean(0)) / (Z.std(0) + 1e-6), dim=1)
        s = z @ z.T; s.fill_diagonal_(-2)
        nb = s.topk(k, 1).indices
        A = torch.zeros(N, N); A.scatter_(1, nb, 1.0)
        W = 0.5 * (A + A.T)                     # symmetric (mutual edges get weight 1, one-way 0.5)
        W = W / W.sum(1, keepdim=True).clamp_min(1e-6)
        return 0.5 * torch.eye(N) + 0.5 * W      # lazy walk: half self, half neighbourhood mean

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    t0 = time.time()
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); pred = nn.Sequential(nn.Linear(EMB_DIM, 64), nn.GELU(), nn.Linear(64, EMB_DIM))
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X); N = len(Xt); lam = 0.05; T = time_budget_s * 0.82; B = 256
    Xc = clean_view(Xt); P = None; WARM = 0.2; REFRESH = 0.06; next_refresh = WARM; step = 0
    while True:
        frac = (time.time() - t0) / T
        if frac >= 1.0: break
        set_lr(opt, frac)
        if step % 3 == 0:                                    # memory bank of clean latents of the whole pool
            with torch.no_grad(): bank = enc(Xc)
        if frac >= next_refresh:
            P = walk_matrix(bank); next_refresh = frac + REFRESH
        idx = torch.randint(0, N, (B,), generator=gen)
        z = enc(torch.cat([make_view(Xt[idx], gen, n_drop=(4, 9)), Xc[idx]])); zc, zt = z[:B], z[B:]
        if P is None:
            tgt = zt                                         # warm-up: predict own clean latent
        else:                                                # diffusion-averaged clean target: own latent (grad) + neighbour mean (bank)
            Pi = P[idx]; self_w = Pi[torch.arange(B), idx].unsqueeze(1)
            Pi = Pi.clone(); Pi[torch.arange(B), idx] = 0
            tgt = self_w * zt + Pi @ bank
        loss_pred = F.mse_loss(pred(zc), tgt)
        if P is not None:                                    # explicit Laplacian (Dirichlet) energy on clean latents
            loss_pred = loss_pred + 0.3 * F.mse_loss(zt, tgt.detach())
        loss = (1 - lam) * loss_pred + lam * (0.75 * sigreg(zt) + 0.25 * sigreg(zc, n_dirs=16))
        opt.zero_grad(); loss.backward(); opt.step(); step += 1
    return finish(enc)
