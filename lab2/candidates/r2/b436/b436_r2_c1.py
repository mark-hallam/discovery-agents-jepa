# IDEA: Question "the JEPA encoder should be a deep nonlinear MLP": PCA wins here because a linear map keeps the probe-friendly pixel geometry. Borrow the residual/skip idea (linear model + nonlinear correction, as in ResNets and semiparametric regression): z = W x + MLP(x), with the linear path given a larger learning rate, trained with the round-1 best objective (masked views predict a mean-shift target: EMA clean embedding averaged with its latent kNN) plus SIGReg.
# TAGS: architecture, objective, target-encoder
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

def all_shifts(x):
    # (B,64) -> (B,9,64): the 9 copies shifted by up to 1 pixel (zero padded); index 4 is unshifted
    B = x.shape[0]
    img = F.pad(x.view(B, 1, 8, 8), (1, 1, 1, 1))
    return img.unfold(2, 8, 1).unfold(3, 8, 1).reshape(B, 9, 64)

def rand_mask(B, gen, max_drop):
    rank = torch.rand(B, 16, generator=gen).argsort(1).argsort(1)
    n_drop = torch.randint(0, max_drop + 1, (B, 1), generator=gen)
    keep = (rank >= n_drop).float()
    return keep, keep.view(B, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3).reshape(B, 64)

def make_view(x, gen, max_drop=6):
    # per-sample random shift (0..8 index), then drop 0..max_drop of 16 2x2 patches
    B = x.shape[0]
    s = torch.randint(0, 9, (B,), generator=gen)
    img = all_shifts(x)[torch.arange(B), s]
    keep, mask = rand_mask(B, gen, max_drop)
    return torch.cat([img * mask, mask], 1), s, keep

def clean_view(x):
    return torch.cat([x, torch.ones_like(x)], 1)

def set_lr(opt, frac, base=2e-3, warm=0.03):
    lr = base * frac / warm if frac < warm else base * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(1.0, (frac - warm) / (1 - warm)))))
    for g in opt.param_groups: g['lr'] = lr

def ema(tgt, enc, m=0.98):
    with torch.no_grad():
        for pt, po in zip(tgt.parameters(), enc.parameters()): pt.mul_(m).add_(po, alpha=1 - m)

class Encoder(nn.Module):
    # learned linear path (keeps linear pixel geometry, like PCA would) + nonlinear residual MLP
    def __init__(self):
        super().__init__()
        self.lin = nn.Linear(128, EMB_DIM)
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
        self.gate = nn.Parameter(torch.tensor(0.3))
    def forward(self, v): return self.lin(v) + self.gate * self.net(v)

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    torch.set_num_threads(1)
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); pred = nn.Sequential(nn.Linear(EMB_DIM, 64), nn.GELU(), nn.Linear(64, EMB_DIM))
    tgt = copy.deepcopy(enc)
    for p in tgt.parameters(): p.requires_grad_(False)
    lin_params = list(enc.lin.parameters()) + [enc.gate]
    other = list(enc.net.parameters()) + list(pred.parameters())
    opt = torch.optim.AdamW([{'params': other, 'mult': 1.0}, {'params': lin_params, 'mult': 2.0, 'weight_decay': 0.0}], lr=2e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X.astype(np.float32)); N = len(Xt); Xc = clean_view(Xt)
    lam = 0.05; t0 = time.time(); T = time_budget_s * 0.82; step = 0; K = 5; nn_idx = None; bank = None
    while True:
        frac = (time.time() - t0) / T
        if frac >= 1: break
        set_lr(opt, frac)
        for g in opt.param_groups: g['lr'] *= g['mult']
        if step % 25 == 0:
            with torch.no_grad():
                bank = tgt(Xc)
                if frac > 0.15:
                    zb_ = (bank - bank.mean(0)) / (bank.std(0) + 1e-6)
                    nn_idx = torch.cdist(zb_, zb_).topk(min(K, N), largest=False).indices
        idx = torch.randint(0, N, (256,), generator=gen)
        b = Xt[idx]
        with torch.no_grad():
            if nn_idx is None: target = bank[idx]
            else: target = 0.5 * bank[idx] + 0.5 * bank[nn_idx[idx][:, 1:]].mean(1)
        za = enc(make_view(b, gen)[0]); zb = enc(make_view(b, gen)[0]); zc = enc(Xc[idx])
        pa, pb = pred(za), pred(zb)
        loss_pred = F.mse_loss(pa, target) + F.mse_loss(pb, target) + 0.5 * (F.mse_loss(pa, zb.detach()) + F.mse_loss(pb, za.detach()))
        loss = (1 - lam) * loss_pred + lam * (sigreg(zc) + 0.5 * (sigreg(za) + sigreg(zb))) / 2
        opt.zero_grad(); loss.backward(); opt.step(); step += 1
        ema(tgt, enc)
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            return enc(clean_view(torch.from_numpy(Xnp.astype(np.float32)))).numpy()
    return encode
