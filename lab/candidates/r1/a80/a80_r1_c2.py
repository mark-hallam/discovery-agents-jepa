# IDEA: Standard LeJEPA multi-view setup: draw 4 masked/shifted views per image and have the predictor map each view's embedding to the mean embedding of the other 3 views, with SIGReg averaged over all views; more views give a lower-variance latent target and more training signal per image per step.
# TAGS: views, objective
import time, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
try:
    import torch._dynamo  # optimizer.step() lazily imports this (~2-3 s); do it at load time, not inside the budget
except Exception:
    pass

EMB_DIM = 16
N_VIEWS = 4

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

def make_view(x, gen):
    # Same view distribution as the baseline (batch-level shift, drop 4 of 16 2x2 patches), masking vectorised.
    B = x.shape[0]
    img = x.view(B, 1, 8, 8)
    img = F.pad(img, (1, 1, 1, 1))
    dx, dy = torch.randint(0, 3, (2,), generator=gen).tolist()
    img = img[:, :, dy:dy + 8, dx:dx + 8]
    drop = torch.rand(B, 16, generator=gen).argsort(1)[:, :4]
    keep = torch.ones(B, 16); keep.scatter_(1, drop, 0.)
    mask = keep.view(B, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3)
    img = img * mask
    return torch.cat([img.reshape(B, 64), mask.reshape(B, 64)], 1)

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
    def forward(self, v): return self.net(v)

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); pred = nn.Sequential(nn.Linear(EMB_DIM, 64), nn.GELU(), nn.Linear(64, EMB_DIM))
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(np.ascontiguousarray(X, dtype=np.float32)); lam = 0.05; t0 = time.time(); steps = 0
    V = N_VIEWS; B = 192
    while time.time() - t0 < time_budget_s * 0.85 and steps < 1500:
        b = Xt[torch.randint(0, len(Xt), (B,), generator=gen)]
        views = torch.cat([make_view(b, gen) for _ in range(V)], 0)     # (V*B, 128)
        z = enc(views).view(V, B, EMB_DIM)
        p = pred(z)
        tot = z.sum(0, keepdim=True)
        target = (tot - z) / (V - 1)                                     # mean of the other views
        loss_pred = 2 * F.mse_loss(p, target)                               # x2 matches baseline weight (two MSE terms)
        loss_reg = sum(sigreg(z[i]) for i in range(V)) / V
        loss = (1 - lam) * loss_pred + lam * loss_reg
        opt.zero_grad(); loss.backward(); opt.step(); steps += 1
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(np.asarray(Xnp, dtype=np.float32))
            v = torch.cat([x, torch.ones_like(x)], 1)
            return np.nan_to_num(enc(v).numpy())
    return encode
