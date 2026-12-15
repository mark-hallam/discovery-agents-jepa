# IDEA: Bottlenecked high-dimensional latent prediction (data2vec-style): from the 16-d embedding of a masked view (and of the clean view) a wide predictor must predict the EMA target encoder's standardised 512-d HIDDEN features of the clean image. Predicting a target much richer than the embedding makes the 16 dims a nonlinear "PCA of the latent" that keeps information instead of only invariances; SIGReg still shapes the 16-d space.
# TAGS: objective, target-encoder, predictor
import time, math, copy, numpy as np, torch, torch.nn as nn, torch.nn.functional as F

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

def shift(x, gen):
    # per-sample random shift by up to 1 pixel (vectorised)
    B = x.shape[0]
    img = F.pad(x.view(B, 1, 8, 8), (1, 1, 1, 1))
    allv = torch.stack([img[:, 0, dy:dy + 8, dx:dx + 8] for dy in range(3) for dx in range(3)], 0)
    idx = torch.randint(0, 9, (B,), generator=gen)
    return allv[idx, torch.arange(B)]                      # (B,8,8)

def up(keep):
    # (B,16) patch keep-mask -> (B,8,8) pixel mask
    B = keep.shape[0]
    return keep.view(B, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3).view(B, 8, 8)

def rand_keep(B, n_drop, gen):
    rank = torch.rand(B, 16, generator=gen).argsort(1).argsort(1)
    if not torch.is_tensor(n_drop): n_drop = torch.full((B,), n_drop)
    return (rank >= n_drop.view(B, 1)).float()

def view(img, keep):
    B = img.shape[0]; m = up(keep)
    return torch.cat([(img * m).reshape(B, 64), m.reshape(B, 64)], 1)

def set_lr(opt, base, frac, warm=0.03):
    lr = base * (frac / warm if frac < warm else 0.5 * (1 + math.cos(math.pi * min(1.0, (frac - warm) / (1 - warm)))) * 0.98 + 0.02)
    for g in opt.param_groups: g['lr'] = lr

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.l1 = nn.Linear(128, 256); self.l2 = nn.Linear(256, 256); self.l3 = nn.Linear(256, EMB_DIM)
    def feats(self, v):
        h1 = F.gelu(self.l1(v)); h2 = F.gelu(self.l2(h1))
        return h1, h2, self.l3(h2)
    def forward(self, v): return self.feats(v)[2]

def std_feat(h):
    return (h - h.mean(0, keepdim=True)) / (h.std(0, keepdim=True) + 1e-2)

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); tgt = copy.deepcopy(enc)
    for p in tgt.parameters(): p.requires_grad_(False)
    pred = nn.Sequential(nn.Linear(EMB_DIM, 256), nn.GELU(), nn.Linear(256, 512))    # 16-d -> hidden-feature target
    predz = nn.Sequential(nn.Linear(EMB_DIM, 64), nn.GELU(), nn.Linear(64, EMB_DIM))  # 16-d -> clean embedding
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()) + list(predz.parameters()), lr=2e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X); lam = 0.05; t0 = time.time(); T = time_budget_s * 0.82; B = 256
    while True:
        frac = (time.time() - t0) / T
        if frac >= 1: break
        set_lr(opt, 2e-3, frac)
        b = Xt[torch.randint(0, len(Xt), (B,), generator=gen)]
        ones = torch.ones(B, 16)
        vt = view(shift(b, gen), ones)                       # clean (shift-only) view
        vc = view(shift(b, gen), rand_keep(B, torch.randint(4, 10, (B,), generator=gen), gen))
        with torch.no_grad():
            h1, h2, _ = tgt.feats(vt)
            y = torch.cat([std_feat(h1), std_feat(h2)], 1)   # (B,512) rich latent target
        zt = enc(vt); zc = enc(vc)
        loss_hid = (F.mse_loss(pred(zc), y) + F.mse_loss(pred(zt), y)) / 2
        loss_z = F.mse_loss(predz(zc), zt)                   # ordinary 16-d JEPA term (context -> clean)
        loss = (1 - lam) * (loss_hid + 0.5 * loss_z) + lam * (sigreg(zt) + sigreg(zc)) / 2
        opt.zero_grad(); loss.backward(); opt.step()
        tau = 0.98 + 0.019 * min(1.0, frac)
        with torch.no_grad():
            for pt_, po in zip(tgt.parameters(), enc.parameters()): pt_.mul_(tau).add_(po.detach(), alpha=1 - tau)
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32))
            v = torch.cat([x, torch.ones_like(x)], 1)
            return enc(v).numpy()
    return encode
