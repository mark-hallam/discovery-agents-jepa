# IDEA: Redundant anti-collapse: keep SIGReg but with 2x more random directions (lower-variance estimate), and add VICReg-style variance-hinge and off-diagonal covariance penalties so all 16 dims stay used and decorrelated even if one regulariser is weak on a given batch; predictor gets a residual path. Spread-out, decorrelated features should suit a 10-shot linear probe.
# TAGS: regularizer, objective, predictor
import time, numpy as np, torch, torch.nn as nn, torch.nn.functional as F

EMB_DIM = 16

def sigreg(z, n_dirs=128, n_t=17):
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

def var_cov(z):
    zc = z - z.mean(0)
    std = torch.sqrt(zc.var(0) + 1e-4)
    v = F.relu(1.0 - std).mean()
    cov = (zc.T @ zc) / (z.shape[0] - 1)
    off = cov - torch.diag(torch.diag(cov))
    c = (off ** 2).sum() / z.shape[1]
    return v, c

def make_view(x, gen):
    # same view family as baseline (shift up to 1 px, drop 4 of 16 2x2 patches) but per-sample and vectorised
    B = x.shape[0]
    img = F.pad(x.view(B, 1, 8, 8), (1, 1, 1, 1))
    patches = img.unfold(2, 8, 1).unfold(3, 8, 1).reshape(B, 9, 8, 8)
    s = torch.randint(0, 9, (B,), generator=gen)
    img = patches[torch.arange(B), s].reshape(B, 1, 8, 8)
    keep = torch.ones(B, 16)
    idx = torch.rand(B, 16, generator=gen).argsort(1)[:, :4]
    keep.scatter_(1, idx, 0.0)
    mask = keep.view(B, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3)
    img = img * mask
    return torch.cat([img.reshape(B, 64), mask.reshape(B, 64)], 1)

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
    def forward(self, v): return self.net(v)

class Predictor(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(EMB_DIM, 64), nn.GELU(), nn.Linear(64, EMB_DIM))
    def forward(self, z): return z + self.net(z)

def train(X, seed, time_budget_s):
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); pred = Predictor()
    params = list(enc.parameters()) + list(pred.parameters())
    opt = torch.optim.AdamW(params, lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(np.ascontiguousarray(X, dtype=np.float32))
    lam = 0.05; mu_v = 0.5; mu_c = 0.05
    t0 = time.time(); deadline = time_budget_s * 0.8; steps = 0
    while time.time() - t0 < deadline and steps < 3000:
        b = Xt[torch.randint(0, len(Xt), (256,), generator=gen)]
        za, zb = enc(make_view(b, gen)), enc(make_view(b, gen))
        loss_pred = F.mse_loss(pred(za), zb) + F.mse_loss(pred(zb), za)
        va, ca = var_cov(za); vb, cb = var_cov(zb)
        loss = (1 - lam) * loss_pred + lam * (sigreg(za) + sigreg(zb)) / 2 \
               + mu_v * (va + vb) / 2 + mu_c * (ca + cb) / 2
        if not torch.isfinite(loss):
            steps += 1; continue
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step(); steps += 1
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(np.asarray(Xnp, dtype=np.float32))
            v = torch.cat([x, torch.ones_like(x)], 1)
            return torch.nan_to_num(enc(v)).numpy()
    return encode
