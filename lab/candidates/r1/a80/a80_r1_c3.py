# IDEA: Add the standard I-JEPA/BYOL momentum target encoder: the predictor regresses stop-gradient embeddings from an EMA copy of the encoder (momentum 0.99 rising to 1 on a cosine), SIGReg stays on the online encoder, and encode() uses the smoother EMA weights; stable targets reduce the noisy chasing of a moving target in short training.
# TAGS: target-encoder, objective
import time, math, copy, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
try:
    import torch._dynamo  # optimizer.step() lazily imports this (~2-3 s); do it at load time, not inside the budget
except Exception:
    pass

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
    tgt = copy.deepcopy(enc)
    for p in tgt.parameters(): p.requires_grad_(False)
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(np.ascontiguousarray(X, dtype=np.float32)); lam = 0.05; t0 = time.time(); steps = 0
    budget = time_budget_s * 0.85; max_steps = 1500; m0 = 0.99
    while time.time() - t0 < budget and steps < max_steps:
        b = Xt[torch.randint(0, len(Xt), (256,), generator=gen)]
        va, vb = make_view(b, gen), make_view(b, gen)
        za, zb = enc(va), enc(vb)
        with torch.no_grad():
            ta, tb = tgt(va), tgt(vb)
        loss_pred = F.mse_loss(pred(za), tb) + F.mse_loss(pred(zb), ta)
        loss = (1 - lam) * loss_pred + lam * (sigreg(za) + sigreg(zb)) / 2
        opt.zero_grad(); loss.backward(); opt.step(); steps += 1
        # momentum schedule driven by whichever limit (time or steps) is closer
        frac = min(1.0, max((time.time() - t0) / budget, steps / max_steps))
        m = 1 - (1 - m0) * 0.5 * (1 + math.cos(math.pi * frac))
        with torch.no_grad():
            for pt, po in zip(tgt.parameters(), enc.parameters()):
                pt.mul_(m).add_(po.detach(), alpha=1 - m)
    tgt.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(np.asarray(Xnp, dtype=np.float32))
            v = torch.cat([x, torch.ones_like(x)], 1)
            return np.nan_to_num(tgt(v).numpy())
    return encode
