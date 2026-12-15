# IDEA: Clean-target JEPA plus cross-image latent prediction: after a warm-up, each masked context view also predicts the clean embedding of a mutual nearest neighbour (mined in the learned embedding space, refreshed periodically, weight ramped). Mutual-kNN pairs are mostly same-class, so prediction across images pulls classes into tight clusters, which is what a 10-label probe needs, while SIGReg on clean embeddings prevents collapse.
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

def shift_bank(Xt):
    # all 9 one-pixel shifts of every image: (9, N, 64). Pure augmentation, nothing fitted.
    img = F.pad(Xt.view(-1, 1, 8, 8), (1, 1, 1, 1))
    return torch.stack([img[:, :, dy:dy + 8, dx:dx + 8].reshape(-1, 64) for dy in range(3) for dx in range(3)])

def patch_mask(B, lo, hi, gen):
    # per-sample number of dropped 2x2 patches in [lo, hi]; returns (B,64) pixel mask
    rank = torch.rand(B, 16, generator=gen).argsort(1).argsort(1)
    n_drop = torch.randint(lo, hi + 1, (B, 1), generator=gen)
    keep = (rank >= n_drop).float()
    return keep.view(B, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3).reshape(B, 64)

def clean_view(x):
    return torch.cat([x, torch.ones_like(x)], 1)

def masked_view(img, mask):
    return torch.cat([img * mask, mask], 1)

def set_lr(opt, base, frac):
    lr = base * min(1.0, frac / 0.03 + 0.05) * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(1.0, frac))))
    for g in opt.param_groups: g['lr'] = lr

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
    def forward(self, v): return self.net(v)

def mine_mutual(enc, Xt, k):
    # mutual k-nearest neighbours in the current embedding space; returns (N,k) index and (N,k) validity
    with torch.no_grad():
        Z = enc(clean_view(Xt))
        d = torch.cdist(Z, Z); d.fill_diagonal_(float('inf'))
        nn_idx = d.topk(k, largest=False).indices                      # (N,k)
        N = Z.shape[0]
        adj = torch.zeros(N, N, dtype=torch.bool); adj[torch.arange(N).unsqueeze(1), nn_idx] = True
        valid = adj.T[torch.arange(N).unsqueeze(1), nn_idx]            # j's list contains i
    return nn_idx, valid.float()

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    torch.set_num_threads(1)
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); pred = nn.Sequential(nn.Linear(EMB_DIM, 64), nn.GELU(), nn.Linear(64, EMB_DIM))
    base_lr = 2e-3
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=base_lr, weight_decay=1e-4)
    Xt = torch.from_numpy(X.astype(np.float32)); N = len(Xt); bank = shift_bank(Xt)
    lam = 0.05; t0 = time.time(); T = time_budget_s * 0.8; B = 256; K = 4
    warm = 0.25; nn_idx = None; valid = None; last_mine = -1.0; steps = 0
    while True:
        frac = (time.time() - t0) / T
        if frac >= 1.0: break
        set_lr(opt, base_lr, frac)
        if frac >= warm and frac - last_mine >= 0.05:
            nn_idx, valid = mine_mutual(enc, Xt, K); last_mine = frac
        idx = torch.randint(0, N, (B,), generator=gen)
        b = Xt[idx]
        zt = enc(clean_view(b))
        w_nb = 0.0
        if nn_idx is not None:
            w_nb = 0.5 * min(1.0, (frac - warm) / 0.25)
            pick = torch.randint(0, K, (B,), generator=gen)
            nb = nn_idx[idx, pick]; ok = valid[idx, pick].unsqueeze(1)
            with torch.no_grad(): zn = enc(clean_view(Xt[nb]))        # neighbour's clean embedding (stop-grad target)
        loss_pred = 0.0; loss_nb = 0.0; reg = sigreg(zt)
        for _ in range(2):
            img = bank[torch.randint(0, 9, (B,), generator=gen), idx]
            zc = enc(masked_view(img, patch_mask(B, 3, 8, gen)))
            p = pred(zc)
            loss_pred = loss_pred + F.mse_loss(p, zt)
            if nn_idx is not None:
                loss_nb = loss_nb + (((p - zn) ** 2) * ok).sum() / (ok.sum() * EMB_DIM + 1e-6)
            reg = reg + 0.5 * sigreg(zc)
        loss = (1 - lam) * (loss_pred + w_nb * loss_nb) / 2 + lam * reg / 2
        opt.zero_grad(); loss.backward(); opt.step(); steps += 1
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            return enc(clean_view(torch.from_numpy(Xnp.astype(np.float32)))).numpy()
    return encode
