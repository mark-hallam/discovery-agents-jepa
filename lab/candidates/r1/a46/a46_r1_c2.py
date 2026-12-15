# IDEA: Encoder gets a learned linear skip path (Linear 128->16 plus a residual MLP) so a robust linear component is always available, and training views use a random 0-6 patch drop so the unmasked view used at encode time is in-distribution; one context view predicts two target views (redundant targets) via a predictor told which patches the target kept.
# TAGS: architecture, views, predictor, masking
import time, math, numpy as np, torch, torch.nn as nn, torch.nn.functional as F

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

def make_view(x, gen, max_drop=6):
    # per-sample shift (up to 1 px) and per-sample drop of 0..max_drop of 16 2x2 patches (vectorised)
    B = x.shape[0]
    img = F.pad(x.view(B, 1, 8, 8), (1, 1, 1, 1))
    patches = img.unfold(2, 8, 1).unfold(3, 8, 1).reshape(B, 9, 8, 8)
    s = torch.randint(0, 9, (B,), generator=gen)
    img = patches[torch.arange(B), s].reshape(B, 1, 8, 8)
    n_drop = torch.randint(0, max_drop + 1, (B, 1), generator=gen)
    rank = torch.rand(B, 16, generator=gen).argsort(1).argsort(1)
    keep = (rank >= n_drop).float()
    mask = keep.view(B, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3)
    img = img * mask
    return torch.cat([img.reshape(B, 64), mask.reshape(B, 64)], 1), keep

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = nn.Linear(128, EMB_DIM)
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
        nn.init.zeros_(self.net[-1].weight); nn.init.zeros_(self.net[-1].bias)
    def forward(self, v): return self.lin(v) + self.net(v)

class Predictor(nn.Module):
    # predicts target embedding from context embedding + target's 16-patch keep mask
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(EMB_DIM + 16, 128), nn.GELU(), nn.Linear(128, EMB_DIM))
    def forward(self, z, keep): return self.net(torch.cat([z, keep], 1))

def train(X, seed, time_budget_s):
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); pred = Predictor()
    params = list(enc.parameters()) + list(pred.parameters())
    opt = torch.optim.AdamW(params, lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(np.ascontiguousarray(X, dtype=np.float32)); lam = 0.05
    t0 = time.time(); deadline = time_budget_s * 0.8; steps = 0; max_steps = 4000
    while time.time() - t0 < deadline and steps < max_steps:
        frac = min(1.0, max((time.time() - t0) / deadline, steps / max_steps))
        for g in opt.param_groups: g['lr'] = 1e-3 * min(1.0, (steps + 1) / 100) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * frac)))
        b = Xt[torch.randint(0, len(Xt), (256,), generator=gen)]
        views = [make_view(b, gen) for _ in range(3)]
        zs = [enc(v) for v, _ in views]
        loss_pred = 0.0; n = 0
        for i in range(3):
            for j in range(3):
                if i != j:
                    loss_pred = loss_pred + F.mse_loss(pred(zs[i], views[j][1]), zs[j]); n += 1
        loss_pred = loss_pred / n
        loss = (1 - lam) * loss_pred + lam * sum(sigreg(z) for z in zs) / 3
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
