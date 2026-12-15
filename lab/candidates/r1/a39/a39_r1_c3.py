# IDEA: Replace overlapping views (each drops 4/16 patches, so they share most pixels) with complementary halves that share no pixels, forcing the latent to capture shape predictable across disjoint parts; encode() averages embeddings over fixed half-views so test inputs match training.
# TAGS: views, masking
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

def make_pair(x, gen):
    # Complementary views: each image's 16 2x2 patches are split at random into two disjoint halves of 8.
    # The views share no pixels, so the predictor cannot match them through low-level overlap.
    B = x.shape[0]
    perm = torch.argsort(torch.rand(B, 16, generator=gen), 1)
    ka = torch.zeros(B, 16); ka.scatter_(1, perm[:, :8], 1.0); kb = 1 - ka
    out = []
    for keep in (ka, kb):
        img = F.pad(x.view(B, 1, 8, 8), (1, 1, 1, 1))
        dx, dy = torch.randint(0, 3, (2,), generator=gen).tolist()
        img = img[:, :, dy:dy + 8, dx:dx + 8]
        mask = keep.view(B, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3)
        out.append(torch.cat([(img * mask).reshape(B, 64), mask.reshape(B, 64)], 1))
    return out

def make_view(x, gen):
    # x: (B, 64). Random shift by up to 1 pixel, then drop 4 of 16 2x2 patches.
    B = x.shape[0]
    img = x.view(B, 1, 8, 8)
    img = F.pad(img, (1, 1, 1, 1))
    dx, dy = torch.randint(0, 3, (2,), generator=gen).tolist()
    img = img[:, :, dy:dy + 8, dx:dx + 8]
    keep = torch.ones(B, 16)
    for b in range(B):
        keep[b, torch.randperm(16, generator=gen)[:4]] = 0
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
    Xt = torch.from_numpy(X); lam = 0.05; t0 = time.time(); steps = 0
    while time.time() - t0 < time_budget_s * 0.9 and steps < 1500:
        b = Xt[torch.randint(0, len(Xt), (256,), generator=gen)]
        va, vb = make_pair(b, gen)
        za, zb = enc(va), enc(vb)
        loss_pred = F.mse_loss(pred(za), zb) + F.mse_loss(pred(zb), za)
        loss = (1 - lam) * loss_pred + lam * (sigreg(za) + sigreg(zb)) / 2
        opt.zero_grad(); loss.backward(); opt.step(); steps += 1
    enc.eval()
    def encode(Xnp):
        # Encode in the training distribution: average the embeddings of K fixed complementary half-views
        # (no shift), instead of feeding a full image the encoder never saw.
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32)); M = x.shape[0]
            g = torch.Generator().manual_seed(1234); K = 8; acc = 0
            for _ in range(K):
                p = torch.randperm(16, generator=g)
                ka = torch.zeros(16); ka[p[:8]] = 1.0
                for keep in (ka, 1 - ka):
                    m = keep.view(4, 4).repeat_interleave(2, 0).repeat_interleave(2, 1).reshape(1, 64).expand(M, 64)
                    acc = acc + enc(torch.cat([x * m, m], 1))
            return (acc / (2 * K)).numpy()
    return encode
