# IDEA: Coarse-graining views (renormalisation-group idea from physics): the context is a shifted image blurred/block-averaged at a random scale (plus light masking), and the target is the clean full-image latent. Only what survives coarse-graining (overall stroke shape, the "relevant" low-frequency directions PCA also keeps) is predictable, so the latent drops pixel-level detail and noise instead of learning patch-dropout trivia; moment-only regulariser leaves room for clusters.
# TAGS: views, objective, regularizer, predictor
import time, numpy as np, torch, torch.nn as nn, torch.nn.functional as F

EMB_DIM = 16

def moment_reg(z):
    zc = z - z.mean(0)
    std = torch.sqrt(zc.var(0) + 1e-4)
    var_l = F.relu(1.0 - std).mean()
    C = (zc.T @ zc) / (z.shape[0] - 1)
    off = C - torch.diag(torch.diag(C))
    return var_l + (off ** 2).sum() / z.shape[1] + (z.mean(0) ** 2).mean()

def gauss_kernel(sigma):
    r = torch.arange(-2, 3, dtype=torch.float32)
    k = torch.exp(-0.5 * (r / sigma) ** 2); k = k / k.sum()
    return (k[:, None] * k[None, :]).view(1, 1, 5, 5)

KERNELS = [gauss_kernel(s) for s in (0.5, 0.8, 1.1, 1.4)]

def coarse_view(x, gen):
    # per-sample shift, then a random coarse-graining level, then drop 0-3 patches
    B = x.shape[0]
    img = F.pad(x.view(B, 1, 8, 8), (1, 1, 1, 1))
    crops = F.unfold(img, 8).transpose(1, 2)
    img = crops[torch.arange(B), torch.randint(0, 9, (B,), generator=gen)].view(B, 1, 8, 8)
    level = torch.randint(0, 6, (B,), generator=gen)   # 0: none, 1-4: gaussian blur, 5: 2x2 block average
    outs = [img] + [F.conv2d(F.pad(img, (2, 2, 2, 2), mode='replicate'), k) for k in KERNELS]
    outs.append(F.interpolate(F.avg_pool2d(img, 2), scale_factor=2, mode='nearest'))
    stack = torch.stack(outs, 1)                         # (B, 6, 1, 8, 8)
    img = stack[torch.arange(B), level].reshape(B, 64)
    n_drop = torch.randint(0, 4, (B, 1), generator=gen)
    order = torch.rand(B, 16, generator=gen).argsort(1)
    keep = (order.argsort(1) >= n_drop).float()
    mask = keep.view(B, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3).reshape(B, 64)
    return torch.cat([img * mask, mask], 1), F.one_hot(level, 6).float()

def clean_view(x):
    return torch.cat([x, torch.ones_like(x)], 1)

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
    def forward(self, v): return self.net(v)

def train(X, seed, time_budget_s):
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder()
    pred = nn.Sequential(nn.Linear(EMB_DIM + 6, 128), nn.GELU(), nn.Linear(128, EMB_DIM))  # told the coarse-graining level
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(np.asarray(X, dtype=np.float32)); N = len(Xt)
    t0 = time.time(); steps = 0
    while True:
        el = time.time() - t0
        if el + 3 * el / max(steps, 1) > time_budget_s * 0.75: break
        steps += 1
        b = Xt[torch.randint(0, N, (256,), generator=gen)]
        va, lvl = coarse_view(b, gen)
        za = enc(va); zc = enc(clean_view(b))
        loss_pred = F.mse_loss(pred(torch.cat([za, lvl], 1)), zc)
        loss = loss_pred + (moment_reg(zc) + moment_reg(za)) / 2
        opt.zero_grad(); loss.backward(); opt.step()
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(np.asarray(Xnp, dtype=np.float32))
            return enc(clean_view(x)).numpy()
    return encode
