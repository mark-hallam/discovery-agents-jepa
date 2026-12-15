# IDEA: Make the encoder shift-invariant by construction (Reynolds/group averaging from invariant theory): embedding = mean of an MLP over all 9 one-pixel shifts of the input, so the JEPA objective spends no capacity learning translation invariance. Also vectorized per-sample views and a time-based cosine schedule so far more steps fit in the budget.
# TAGS: architecture, views, optimisation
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

def shift_batch(img, dx, dy):
    # img (B,C,8,8); dx,dy (B,) in {0,1,2}; zero padding
    B, C = img.shape[:2]
    P = F.pad(img, (1, 1, 1, 1))
    ar = torch.arange(8)
    rows = (dy[:, None] + ar)[:, None, :, None].expand(B, C, 8, 8)
    cols = (dx[:, None] + ar)[:, None, None, :].expand(B, C, 8, 8)
    flat = P.reshape(B, C, 100)
    idx = rows * 10 + cols
    return flat.gather(2, idx.reshape(B, C, 64)).reshape(B, C, 8, 8)

def make_view(x, gen):
    B = x.shape[0]
    img = x.view(B, 1, 8, 8)
    d = torch.randint(0, 3, (2, B), generator=gen)
    img = shift_batch(img, d[0], d[1])
    keep = (torch.rand(B, 16, generator=gen).argsort(1) >= 4).float()
    mask = keep.view(B, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3)
    return torch.cat([img * mask, mask], 1)  # (B,2,8,8)

SHIFTS = [(a, b) for a in range(3) for b in range(3)]

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
    def forward(self, v):  # v (B,2,8,8)
        B = v.shape[0]
        outs = []
        for (a, b) in SHIFTS:
            dx = torch.full((B,), a, dtype=torch.long); dy = torch.full((B,), b, dtype=torch.long)
            outs.append(shift_batch(v, dx, dy).reshape(B, 128))
        h = self.net(torch.cat(outs, 0)).view(len(SHIFTS), B, EMB_DIM)
        return h.mean(0)  # group average over the shift set

def train(X, seed, time_budget_s):
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); pred = nn.Sequential(nn.Linear(EMB_DIM, 64), nn.GELU(), nn.Linear(64, EMB_DIM))
    base_lr = 1e-3
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=base_lr, weight_decay=1e-4)
    Xt = torch.from_numpy(np.asarray(X, dtype=np.float32)); lam = 0.05; t0 = time.time(); budget = time_budget_s * 0.85
    while True:
        el = time.time() - t0
        if el > budget: break
        for g in opt.param_groups: g['lr'] = base_lr * 0.5 * (1 + math.cos(math.pi * min(1.0, el / budget)))
        b = Xt[torch.randint(0, len(Xt), (256,), generator=gen)]
        za, zb = enc(make_view(b, gen)), enc(make_view(b, gen))
        loss_pred = F.mse_loss(pred(za), zb) + F.mse_loss(pred(zb), za)
        loss = (1 - lam) * loss_pred + lam * (sigreg(za) + sigreg(zb)) / 2
        opt.zero_grad(); loss.backward(); opt.step()
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(np.asarray(Xnp, dtype=np.float32)).view(-1, 1, 8, 8)
            v = torch.cat([x, torch.ones_like(x)], 1)
            return enc(v).numpy()
    return encode
