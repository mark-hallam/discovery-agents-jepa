# IDEA: Replace the soft SIGReg penalty with exact batch whitening (Cholesky) inside the loss, so collapse is impossible by construction, and use a near-linear encoder (linear map + zero-init residual MLP) with a linear predictor: the JEPA then solves a CCA-like problem, finding the 16 directions most predictable across shift/mask views rather than PCA's max-variance ones, which should keep few-label linear probing strong.
# TAGS: regularizer, objective, architecture, predictor
import time, math, numpy as np, torch, torch.nn as nn, torch.nn.functional as F

EMB_DIM = 16

def whiten(z, eps=1e-3):
    zc = z - z.mean(0, keepdim=True)
    C = zc.T @ zc / (z.shape[0] - 1) + eps * torch.eye(z.shape[1])
    L = torch.linalg.cholesky(C)
    return torch.linalg.solve_triangular(L, zc.T, upper=False).T

def shift_batch(img, dx, dy):
    B, C = img.shape[:2]
    P = F.pad(img, (1, 1, 1, 1))
    ar = torch.arange(8)
    rows = (dy[:, None] + ar)[:, None, :, None].expand(B, C, 8, 8)
    cols = (dx[:, None] + ar)[:, None, None, :].expand(B, C, 8, 8)
    idx = rows * 10 + cols
    return P.reshape(B, C, 100).gather(2, idx.reshape(B, C, 64)).reshape(B, C, 8, 8)

def make_view(x, gen):
    B = x.shape[0]
    img = x.view(B, 1, 8, 8)
    d = torch.randint(0, 3, (2, B), generator=gen)
    img = shift_batch(img, d[0], d[1])
    keep = (torch.rand(B, 16, generator=gen).argsort(1) >= 4).float()
    mask = keep.view(B, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3)
    return torch.cat([(img * mask).reshape(B, 64), mask.reshape(B, 64)], 1)

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = nn.Linear(128, EMB_DIM)
        self.res = nn.Sequential(nn.Linear(128, 128), nn.GELU(), nn.Linear(128, EMB_DIM))
        nn.init.zeros_(self.res[2].weight); nn.init.zeros_(self.res[2].bias)
    def forward(self, v): return self.lin(v) + self.res(v)

def train(X, seed, time_budget_s):
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); pred = nn.Linear(EMB_DIM, EMB_DIM)
    with torch.no_grad(): pred.weight.copy_(torch.eye(EMB_DIM)); pred.bias.zero_()
    base_lr = 2e-3
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=base_lr, weight_decay=1e-4)
    Xt = torch.from_numpy(np.asarray(X, dtype=np.float32)); t0 = time.time(); budget = time_budget_s * 0.85
    while True:
        el = time.time() - t0
        if el > budget: break
        for g in opt.param_groups: g['lr'] = base_lr * 0.5 * (1 + math.cos(math.pi * min(1.0, el / budget)))
        b = Xt[torch.randint(0, len(Xt), (512,), generator=gen)]
        za, zb = enc(make_view(b, gen)), enc(make_view(b, gen))
        wa, wb = whiten(za), whiten(zb)
        # latent prediction between whitened views (whitening makes collapse impossible)
        loss = F.mse_loss(pred(wa), wb) + F.mse_loss(pred(wb), wa)
        # anchor the raw output scale near unit variance (whitening is scale-blind; probe is not)
        loss = loss + 0.1 * (((za.var(0) - 1) ** 2).mean() + ((zb.var(0) - 1) ** 2).mean())
        opt.zero_grad(); loss.backward(); opt.step()
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(np.asarray(Xnp, dtype=np.float32))
            v = torch.cat([x, torch.ones_like(x)], 1)
            return enc(v).numpy()
    return encode
