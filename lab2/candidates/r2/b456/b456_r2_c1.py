# IDEA: Clean-target JEPA plus neighbour context: masked, shifted views of the image AND of one of its k nearest unlabeled neighbours (pixel kNN, later re-mined in latent space) all predict the embedding of the clean, unshifted image; the in-distribution clean target (best r1 idea) is combined with cross-image prediction that pulls same-digit images together.
# TAGS: data-use, objective, views, masking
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

def shift_batch(x, gen):
    # per-sample random shift by up to 1 pixel (vectorised). returns (B,8,8)
    B = x.shape[0]
    img = F.pad(x.view(B, 8, 8), (1, 1, 1, 1))
    d = torch.randint(0, 3, (B, 2), generator=gen)
    ar = torch.arange(8)
    rows = (d[:, 1:2] + ar).view(B, 8, 1).expand(B, 8, 8)
    cols = (d[:, 0:1] + ar).view(B, 1, 8).expand(B, 8, 8)
    return img[torch.arange(B).view(B, 1, 1), rows, cols]

def patch_mask(B, n_drop, gen):
    r = torch.rand(B, 16, generator=gen)
    keep = (r.argsort(1).argsort(1) >= n_drop).float()
    return keep.view(B, 4, 4).repeat_interleave(2, 1).repeat_interleave(2, 2)

def ctx_view(b, gen, lo=3, hi=8):
    B = b.shape[0]
    img = shift_batch(b, gen)
    n_drop = int(torch.randint(lo, hi + 1, (1,), generator=gen))
    mask = patch_mask(B, n_drop, gen)
    return torch.cat([(img * mask).reshape(B, 64), mask.reshape(B, 64)], 1)

def clean_view(x):
    return torch.cat([x, torch.ones_like(x)], 1)

def knn_idx(F_, k):
    # k nearest neighbours (excluding self), cosine on centred features; only used to choose which image is the context
    f = F_ - F_.mean(0, keepdim=True); f = f / (f.norm(dim=1, keepdim=True) + 1e-8)
    s = f @ f.t(); s.fill_diagonal_(-2)
    return s.topk(k, dim=1).indices

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
    def forward(self, v): return self.net(v)

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    t0 = time.time(); torch.set_num_threads(1)
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); pred = nn.Sequential(nn.Linear(EMB_DIM, 64), nn.GELU(), nn.Linear(64, EMB_DIM))
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=2e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X.astype(np.float32)); N = len(Xt); lam = 0.05; K = 3
    nn_pix = knn_idx(Xt, K); nn_cur = nn_pix
    train_time = time_budget_s * 0.8; B = 256; next_remine = 0.4
    while True:
        frac = (time.time() - t0) / train_time
        if frac >= 1.0: break
        lr = 2e-3 * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * frac)))
        for g in opt.param_groups: g['lr'] = lr
        if frac >= next_remine:
            with torch.no_grad():
                nn_lat = knn_idx(enc(clean_view(Xt)), K)
            nn_cur = torch.cat([nn_pix[:, :2], nn_lat], 1)
            next_remine += 0.2
        idx = torch.randint(0, N, (B,), generator=gen)
        j = nn_cur[idx, torch.randint(0, nn_cur.shape[1], (B,), generator=gen)]
        b, bn = Xt[idx], Xt[j]
        zt = enc(clean_view(b))                        # clean target, exactly what encode() sees
        z1 = enc(ctx_view(b, gen)); z2 = enc(ctx_view(b, gen))
        zn = enc(ctx_view(bn, gen, 1, 5))             # neighbour context, lightly masked
        w = 0.5 * min(1.0, frac / 0.2)               # warm the neighbour term in
        loss_pred = (F.mse_loss(pred(z1), zt) + F.mse_loss(pred(z2), zt) + w * F.mse_loss(pred(zn), zt)) / (2 + w)
        reg = sigreg(zt) + 0.5 * (sigreg(z1) + sigreg(z2)) / 2
        loss = (1 - lam) * loss_pred + lam * reg
        opt.zero_grad(); loss.backward(); opt.step()
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32))
            return enc(clean_view(x)).numpy()
    return encode
