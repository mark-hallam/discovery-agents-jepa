# IDEA: Merge the two round-1 mechanisms that helped most: non-Gaussian second-moment regulariser + Sinkhorn prototype-code prediction (b336_c3), and a CLEAN unmasked target (b962_c1). Two masked views predict each other AND the latent and balanced prototype code of the clean image, so the cluster structure is formed on exactly the inputs encode() sees.
# TAGS: objective, regularizer, masking, views
import time, math, numpy as np, torch, torch.nn as nn, torch.nn.functional as F

EMB_DIM = 16

def shift(x, gen):
    # per-sample random shift by up to 1 pixel (vectorised)
    B = x.shape[0]
    img = F.pad(x.view(B, 8, 8), (1, 1, 1, 1))
    win = img.unfold(1, 8, 1).unfold(2, 8, 1)          # (B,3,3,8,8)
    dy = torch.randint(0, 3, (B,), generator=gen); dx = torch.randint(0, 3, (B,), generator=gen)
    return win[torch.arange(B), dy, dx].reshape(B, 64)

def mask_view(img, gen, lo, hi):
    # drop between lo and hi (inclusive) of the 16 2x2 patches, per sample; append mask channel
    B = img.shape[0]
    rank = torch.rand(B, 16, generator=gen).argsort(1).argsort(1)
    n_drop = torch.randint(lo, hi + 1, (B, 1), generator=gen)
    keep = (rank >= n_drop).float()
    mask = keep.view(B, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3).reshape(B, 64)
    return torch.cat([img * mask, mask], 1)

def clean_view(img):
    return torch.cat([img, torch.ones_like(img)], 1)

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
    def forward(self, v): return self.net(v)

def set_lr(opt, frac, base=1e-3):
    lr = base * max(0.05, 0.5 * (1 + math.cos(math.pi * min(1.0, frac))))
    for g in opt.param_groups: g['lr'] = lr

def cov_reg(z):
    # second-moment-only anti-collapse: unit variance, decorrelated (no Gaussianity demanded)
    z = z - z.mean(0)
    std = torch.sqrt(z.var(0) + 1e-4)
    var_loss = F.relu(1.0 - std).mean() + 0.1 * (std - 1.0).pow(2).mean()
    c = (z.t() @ z) / (z.shape[0] - 1)
    off = c - torch.diag(torch.diag(c))
    return var_loss + off.pow(2).sum() / z.shape[1]

@torch.no_grad()
def sinkhorn(scores, eps=0.05, iters=3):
    Q = torch.exp((scores - scores.max()) / eps).t()        # (K,B)
    Q = Q / Q.sum()
    K, B = Q.shape
    for _ in range(iters):
        Q = Q / (Q.sum(1, keepdim=True) + 1e-12) / K
        Q = Q / (Q.sum(0, keepdim=True) + 1e-12) / B
    return (Q * B).t()

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); pred = nn.Sequential(nn.Linear(EMB_DIM, 64), nn.GELU(), nn.Linear(64, EMB_DIM))
    protos = nn.Linear(EMB_DIM, 40, bias=False)
    params = list(enc.parameters()) + list(pred.parameters()) + list(protos.parameters())
    opt = torch.optim.AdamW(params, lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X.astype(np.float32)); t0 = time.time(); T = time_budget_s * 0.8
    tau = 0.1; B = 256
    def logits(z):
        return F.normalize(z, dim=1) @ F.normalize(protos.weight, dim=1).t()
    def ce(q, p):
        return -(q * F.log_softmax(logits(p) / tau, 1)).sum(1).mean()
    while True:
        el = time.time() - t0
        if el >= T: break
        frac = el / T
        set_lr(opt, frac)
        b = Xt[torch.randint(0, len(Xt), (B,), generator=gen)]
        va = mask_view(shift(b, gen), gen, 3, 7); vb = mask_view(shift(b, gen), gen, 3, 7)
        vc = clean_view(shift(b, gen))
        z = enc(torch.cat([va, vb, vc], 0)); za, zb, zc = z[:B], z[B:2 * B], z[2 * B:]
        pa, pb = pred(za), pred(zb)
        loss_pred = 0.5 * (F.mse_loss(pa, zb) + F.mse_loss(pb, za)) + 0.5 * (F.mse_loss(pa, zc) + F.mse_loss(pb, zc))
        qa, qb, qc = sinkhorn(logits(za).detach()), sinkhorn(logits(zb).detach()), sinkhorn(logits(zc).detach())
        loss_code = 0.5 * (ce(qb, pa) + ce(qa, pb)) + 0.5 * (ce(qc, pa) + ce(qc, pb))
        w = min(1.0, frac / 0.1)                            # ramp the code loss in
        loss = loss_pred + 0.5 * w * loss_code + (cov_reg(za) + cov_reg(zb) + cov_reg(zc)) * (2.0 / 3.0)
        opt.zero_grad(); loss.backward(); opt.step()
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32))
            return enc(clean_view(x)).numpy()
    return encode
