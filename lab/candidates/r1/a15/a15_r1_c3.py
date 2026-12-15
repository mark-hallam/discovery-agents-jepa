# IDEA: Spend compute at encode time instead of training: the embedding is the average of the learned encoder over the 9 one-pixel shifts (blended with the centred view), giving a shift-invariant, lower-variance feature for the 10-shot probe. Training uses vectorised per-sample-shift views.
# TAGS: other, views
import time, numpy as np, torch, torch.nn as nn, torch.nn.functional as F

EMB_DIM = 16

def sigreg(z, n_dirs=64, n_t=17):
    # Epps-Pulley statistic of random 1-D projections against N(0,1)
    D = z.shape[1]
    A = torch.randn(D, n_dirs, device=z.device); A = A / A.norm(dim=0, keepdim=True)
    p = z @ A                                     # (N, n_dirs)
    t = torch.linspace(-5, 5, n_t, device=z.device)
    pt = p.unsqueeze(-1) * t                      # (N, n_dirs, n_t)
    re = torch.cos(pt).mean(0); im = torch.sin(pt).mean(0)
    target = torch.exp(-0.5 * t ** 2)
    err = (re - target) ** 2 + im ** 2
    w = torch.exp(-0.5 * t ** 2)
    return torch.trapezoid(err * w, t, dim=-1).mean() * z.shape[0]

def make_view(x, gen, mask=True):
    # Vectorised: per-sample random shift by up to 1 pixel, then drop 4 of 16 2x2 patches per sample.
    B = x.shape[0]
    img = F.pad(x.view(B, 1, 8, 8), (1, 1, 1, 1)).reshape(B, 100)
    dx = torch.randint(0, 3, (B,), generator=gen); dy = torch.randint(0, 3, (B,), generator=gen)
    r = torch.arange(8)
    idx = (dy[:, None, None] + r[None, :, None]) * 10 + dx[:, None, None] + r[None, None, :]
    img = torch.gather(img, 1, idx.reshape(B, 64))
    if mask:
        drop = torch.rand(B, 16, generator=gen).argsort(1)[:, :4]
        keep = torch.ones(B, 16).scatter_(1, drop, 0.0)
    else:
        keep = torch.ones(B, 16)
    m = keep.view(B, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3).reshape(B, 64)
    return torch.cat([img * m, m], 1)

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
    def forward(self, v): return self.net(v)

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    t0 = time.time()  # count setup time against the budget too
    torch.manual_seed(seed); torch.set_num_threads(1); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); pred = nn.Sequential(nn.Linear(EMB_DIM, 64), nn.GELU(), nn.Linear(64, EMB_DIM))
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X); lam = 0.05; steps = 0
    dt_step = 0.0
    while time.time() - t0 + 2 * dt_step < time_budget_s * 0.9 and steps < 1500:
        ts = time.time()
        b = Xt[torch.randint(0, len(Xt), (256,), generator=gen)]
        za, zb = enc(make_view(b, gen)), enc(make_view(b, gen))
        loss_pred = F.mse_loss(pred(za), zb) + F.mse_loss(pred(zb), za)
        loss = (1 - lam) * loss_pred + lam * (sigreg(za) + sigreg(zb)) / 2
        opt.zero_grad(); loss.backward(); opt.step(); steps += 1
        dt_step = 0.7 * dt_step + 0.3 * (time.time() - ts) if steps > 1 else time.time() - ts
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32))
            # Average the embedding over all 9 one-pixel shifts (unmasked), the same shift family seen in training.
            B = x.shape[0]; img = F.pad(x.view(B, 1, 8, 8), (1, 1, 1, 1)); zs = []
            for dy in range(3):
                for dx in range(3):
                    xi = img[:, :, dy:dy + 8, dx:dx + 8].reshape(B, 64)
                    zs.append(enc(torch.cat([xi, torch.ones_like(xi)], 1)))
            return (0.5 * enc(torch.cat([x, torch.ones_like(x)], 1)) + 0.5 * torch.stack(zs).mean(0)).numpy()
    return encode
