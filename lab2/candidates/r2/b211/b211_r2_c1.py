# IDEA: Combine the two strongest round-1 signals: Sinkhorn optimal-transport prototype codes (0.878) are now computed from the CLEAN unshifted image (what encode() sees), and three masked views of rising difficulty must predict that clean code and clean latent. Removes the train/test mismatch and gives lower-variance discrete targets.
# TAGS: objective, views, masking, predictor, regularizer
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

@torch.no_grad()
def sinkhorn(scores, eps=0.05, iters=3):
    Q = torch.exp((scores - scores.max()) / eps).T   # (K, B)
    Q = Q / Q.sum()
    K, B = Q.shape
    for _ in range(iters):
        Q = Q / Q.sum(1, keepdim=True) / K
        Q = Q / Q.sum(0, keepdim=True) / B
    return (Q * B).T

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    t0 = time.time()
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder()
    bn_c = nn.BatchNorm1d(EMB_DIM, affine=False)   # clean images (also used by encode)
    bn_v = nn.BatchNorm1d(EMB_DIM, affine=False)   # masked views
    pred = nn.Sequential(nn.Linear(EMB_DIM, 128), nn.GELU(), nn.Linear(128, EMB_DIM))
    NPROTO = 40; protos = nn.Linear(EMB_DIM, NPROTO, bias=False)
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()) + list(protos.parameters()), lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X.astype(np.float32)); N = len(Xt); bank = shifted_bank(Xt)
    temp = 0.1; budget = time_budget_s * 0.85; B = 256; DROPS = (3, 5, 8)
    while True:
        frac = (time.time() - t0) / budget
        if frac >= 1: break
        set_lr(opt, 1e-3, frac)
        with torch.no_grad(): protos.weight.copy_(F.normalize(protos.weight, dim=1))
        idx = torch.randint(0, N, (B,), generator=gen)
        rc = bn_c(enc(full_view(Xt[idx]))); zc = F.normalize(rc, dim=1)
        q = sinkhorn(protos(zc).detach())                       # equal-mass code of the clean image
        vin = torch.cat([make_view(bank, idx, gen, d) for d in DROPS], 0)
        rv = bn_v(enc(vin)); zv = F.normalize(rv, dim=1)
        pv = F.normalize(pred(zv), dim=1)                       # predicted clean latent
        qq = q.repeat(len(DROPS), 1); zt = zc.detach().repeat(len(DROPS), 1)
        loss_code = -(qq * F.log_softmax(protos(pv) / temp, 1)).sum(1).mean()
        loss_lat = (2 - 2 * (pv * zt).sum(1)).mean()
        loss_direct = -(q * F.log_softmax(protos(zc) / temp, 1)).sum(1).mean()
        reg = (sigreg(rc) + sigreg(rv[:B])) / 2                # keeps all 16 dims in use
        loss = loss_code + 0.3 * loss_lat + 0.5 * loss_direct + 0.1 * reg
        opt.zero_grad(); loss.backward(); opt.step()
    enc.eval(); bn_c.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32))
            return (F.normalize(bn_c(enc(full_view(x))), dim=1) * 4.0).numpy()
    return encode
