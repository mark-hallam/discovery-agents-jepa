# IDEA: Question the assumption that prediction must happen in the 16-d space the probe reads. Borrow error-correcting channel codes: the 16-d latent is a bottleneck "message" that a learned expander lifts to a redundant 96-d code; masked views predict the EMA clean-image code there, and SIGReg acts on the wide code, so the 16-d layer need not be Gaussian and can keep cluster structure.
# TAGS: architecture, objective, regularizer, target-encoder, predictor
import time, numpy as np, torch, torch.nn as nn, torch.nn.functional as F

EMB_DIM = 16

def sigreg(z, n_dirs=64, n_t=17):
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

def shifted_bank(Xt):
    # all 9 one-pixel shifts of every image, (9, N, 64); index 4 is the unshifted image
    N = Xt.shape[0]
    img = F.pad(Xt.view(N, 1, 8, 8), (1, 1, 1, 1))
    return torch.stack([img[:, 0, dy:dy + 8, dx:dx + 8].reshape(N, 64) for dy in range(3) for dx in range(3)])

def make_view(bank, idx, gen, n_drop=4):
    # per-sample random shift, then drop n_drop of 16 2x2 patches (vectorised)
    B = idx.shape[0]
    s = torch.randint(0, 9, (B,), generator=gen)
    x = bank[s, idx]
    r = torch.rand(B, 16, generator=gen)
    keep = (r.argsort(1).argsort(1) >= n_drop).float()
    mask = keep.view(B, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3).reshape(B, 64)
    return torch.cat([x * mask, mask], 1)

def full_view(x):
    return torch.cat([x, torch.ones_like(x)], 1)

class Encoder(nn.Module):
    def __init__(self, h=384):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, h), nn.GELU(), nn.Linear(h, h), nn.GELU(), nn.Linear(h, EMB_DIM))
    def forward(self, v): return self.net(v)

def set_lr(opt, base, frac):
    # time-based schedule: short warm-up then cosine decay, so any budget is used fully
    lr = base * min(1.0, frac / 0.03) * (0.5 * (1 + np.cos(np.pi * min(frac, 1.0))) * 0.95 + 0.05)
    for g in opt.param_groups: g['lr'] = lr
import copy
WIDE = 96

class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = Encoder()
        self.bn = nn.BatchNorm1d(EMB_DIM, affine=False)
        self.exp = nn.Sequential(nn.Linear(EMB_DIM, 256), nn.GELU(), nn.Linear(256, WIDE))
    def forward(self, v):
        z = self.bn(self.enc(v))
        return z, self.exp(z)

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    t0 = time.time()
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    net = Net(); tgt = copy.deepcopy(net)
    for p in tgt.parameters(): p.requires_grad_(False)
    pred = nn.Sequential(nn.Linear(WIDE, 256), nn.GELU(), nn.Linear(256, WIDE))
    opt = torch.optim.AdamW(list(net.parameters()) + list(pred.parameters()), lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X.astype(np.float32)); N = len(Xt); bank = shifted_bank(Xt)
    budget = time_budget_s * 0.85; B = 256
    while True:
        frac = (time.time() - t0) / budget
        if frac >= 1: break
        set_lr(opt, 1e-3, frac)
        idx = torch.randint(0, N, (B,), generator=gen)
        clean = full_view(Xt[idx])
        vin = torch.cat([make_view(bank, idx, gen, 4), make_view(bank, idx, gen, 7)], 0)
        zv, hv = net(vin)
        zc, hc = net(clean)                           # online net on clean images: regulariser only
        with torch.no_grad():
            _, ht = tgt(clean); ht = F.normalize(ht, dim=1).repeat(2, 1)
        pv = F.normalize(pred(hv), dim=1)
        loss_pred = (2 - 2 * (pv * ht).sum(1)).mean()
        # anti-collapse lives in the wide code (random 1-D projections of 96-d), with a faint touch on the bottleneck
        reg = (sigreg(hc, n_dirs=128) + sigreg(hv[:B], n_dirs=128)) / 2 + 0.2 * sigreg(zc)
        loss = loss_pred + 0.1 * reg
        opt.zero_grad(); loss.backward(); opt.step()
        m = 0.9 + 0.095 * min(1.0, frac * 2)
        with torch.no_grad():
            for pt_, po in zip(tgt.parameters(), net.parameters()): pt_.mul_(m).add_(po, alpha=1 - m)
            tgt.bn.running_mean.copy_(net.bn.running_mean); tgt.bn.running_var.copy_(net.bn.running_var)
    tgt.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32))
            return tgt(full_view(x))[0].numpy()       # the 16-d bottleneck of the EMA network
    return encode
