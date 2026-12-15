# IDEA: Neighbour-prediction JEPA: besides predicting the other view of the same image, the predictor also predicts the embedding of a masked view of one of the image's k nearest unlabeled neighbours (neighbours re-mined in the learned embedding space during training), pulling same-digit images together so 10 labels per class go further.
# TAGS: data-use, objective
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

def shift_imgs(x, gen):
    # per-sample random shift by up to 1 pixel (vectorised)
    B = x.shape[0]
    img = F.pad(x.view(B, 1, 8, 8), (1, 1, 1, 1))
    stack = torch.stack([img[:, 0, dy:dy + 8, dx:dx + 8] for dy in range(3) for dx in range(3)], 1)  # (B,9,8,8)
    k = torch.randint(0, 9, (B,), generator=gen)
    return stack[torch.arange(B), k]                                                              # (B,8,8)

def patch_mask(B, n_drop, gen):
    # drop n_drop of 16 2x2 patches per sample (vectorised)
    r = torch.rand(B, 16, generator=gen).argsort(1).argsort(1)
    keep = (r >= n_drop).float()
    return keep.view(B, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3).view(B, 8, 8)

def make_view(x, gen, n_drop=4):
    B = x.shape[0]
    img = shift_imgs(x, gen); mask = patch_mask(B, n_drop, gen)
    return torch.cat([(img * mask).reshape(B, 64), mask.reshape(B, 64)], 1)

def clean_view(x):
    return torch.cat([x, torch.ones_like(x)], 1)

def cosine_lr(opt, base, frac):
    lr = base * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(1.0, frac))))
    for g in opt.param_groups: g['lr'] = lr

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
    def forward(self, v): return self.net(v)

def knn_idx(F_, k):
    # k nearest neighbours (excluding self) by cosine similarity of centred features; only used to pick positive pairs
    f = F_ - F_.mean(0, keepdim=True); f = f / (f.norm(dim=1, keepdim=True) + 1e-8)
    s = f @ f.t(); s.fill_diagonal_(-2)
    return s.topk(k, dim=1).indices

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); pred = nn.Sequential(nn.Linear(EMB_DIM, 64), nn.GELU(), nn.Linear(64, EMB_DIM))
    base_lr = 1e-3
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=base_lr, weight_decay=1e-4)
    Xt = torch.from_numpy(X); N = len(Xt); lam = 0.05; K = 4
    nn_pix = knn_idx(Xt, K)          # bootstrap neighbours from raw pixels
    nn_cur = nn_pix; t0 = time.time(); steps = 0
    horizon = time_budget_s * 0.80; next_remine = 0.35
    while True:
        el = time.time() - t0
        if el >= horizon: break
        frac = el / horizon
        cosine_lr(opt, base_lr, frac)
        if frac >= next_remine:      # re-mine neighbours in the learned latent space (intersection-free union with pixel kNN)
            with torch.no_grad():
                nn_lat = knn_idx(enc(clean_view(Xt)), K)
            nn_cur = torch.cat([nn_pix[:, :2], nn_lat], 1)
            next_remine += 0.2
        idx = torch.randint(0, N, (256,), generator=gen)
        j = nn_cur[idx, torch.randint(0, nn_cur.shape[1], (256,), generator=gen)]
        b, bn = Xt[idx], Xt[j]
        za, zb, zn = enc(make_view(b, gen)), enc(make_view(b, gen)), enc(make_view(bn, gen))
        loss_self = F.mse_loss(pred(za), zb) + F.mse_loss(pred(zb), za)
        loss_nbr = F.mse_loss(pred(za), zn) + F.mse_loss(pred(zn), za)
        w = min(1.0, frac / 0.15)    # warm the neighbour term in
        loss_pred = (loss_self + w * loss_nbr) / (1 + w)
        loss = (1 - lam) * loss_pred + lam * (sigreg(za) + sigreg(zb) + sigreg(zn)) / 3
        opt.zero_grad(); loss.backward(); opt.step(); steps += 1
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32))
            return enc(clean_view(x)).numpy()
    return encode
