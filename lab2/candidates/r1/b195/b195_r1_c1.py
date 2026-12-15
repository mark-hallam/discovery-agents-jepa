# IDEA: Make the encoder exactly invariant to the 1-pixel shift group by construction (average an MLP over the 9-shift orbit, unknown border pixels flagged in the mask channel) instead of learning it from shifted views; the JEPA task becomes pure masked-to-clean latent prediction, with the target being the clean orbit-pooled embedding that encode() uses at test time.
# TAGS: architecture, views, target-encoder
import time, math, numpy as np, torch, torch.nn as nn, torch.nn.functional as F

EMB_DIM = 16

def sigreg(z, n_dirs=64, n_t=17):
    # Epps-Pulley statistic of random 1-D projections against N(0,1)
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

def patch_mask(B, n_drop, gen):
    # (B,1,8,8) mask, 1 = visible; drops n_drop of the 16 2x2 patches per sample (vectorised)
    order = torch.rand(B, 16, generator=gen).argsort(1)
    keep = torch.ones(B, 16); keep.scatter_(1, order[:, :n_drop], 0.0)
    return keep.view(B, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3)

def shift_each(img, gen):
    # img: (B,C,8,8); independent shift of up to 1 pixel per sample, zero fill
    B = img.shape[0]
    p = F.pad(img, (1, 1, 1, 1))
    s = torch.randint(0, 9, (B,), generator=gen)
    out = torch.empty_like(img)
    for k in range(9):
        m = s == k
        if m.any():
            dy, dx = divmod(k, 3)
            out[m] = p[m][:, :, dy:dy + 8, dx:dx + 8]
    return out

def orbit(img, mask):
    # img, mask: (B,1,8,8) -> (B*9, 128): all 9 shifts; pixels shifted in from outside are marked unknown
    B = img.shape[0]
    x = F.pad(torch.cat([img * mask, mask], 1), (1, 1, 1, 1))
    vs = [x[:, :, dy:dy + 8, dx:dx + 8].reshape(B, 128) for dy in range(3) for dx in range(3)]
    return torch.stack(vs, 1).reshape(B * 9, 128)

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 192), nn.GELU(), nn.Linear(192, 192), nn.GELU())
        self.head = nn.Linear(192, EMB_DIM)
    def forward(self, img, mask):
        B = img.shape[0]
        h = self.net(orbit(img, mask)).view(B, 9, -1).mean(1)   # orbit pooling -> shift invariant
        return self.head(h)

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); pred = nn.Sequential(nn.Linear(EMB_DIM, 64), nn.GELU(), nn.Linear(64, EMB_DIM))
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X).float(); lam = 0.05; t0 = time.time(); B = 128
    train_s = time_budget_s * 0.8
    while True:
        frac = (time.time() - t0) / train_s
        if frac >= 1: break
        for g in opt.param_groups: g['lr'] = 1e-3 * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * frac)))
        img = Xt[torch.randint(0, len(Xt), (B,), generator=gen)].view(B, 1, 8, 8)
        ones = torch.ones_like(img)
        zc = enc(img, ones)                                   # clean target view (what encode() computes)
        za = enc(img, patch_mask(B, 6, gen))                  # two independently masked context views
        zb = enc(img, patch_mask(B, 6, gen))
        loss_pred = F.mse_loss(pred(za), zc) + F.mse_loss(pred(zb), zc)
        loss = (1 - lam) * loss_pred + lam * (sigreg(zc) + sigreg(za) + sigreg(zb)) / 3
        opt.zero_grad(); loss.backward(); opt.step()
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32)).view(-1, 1, 8, 8)
            return enc(x, torch.ones_like(x)).numpy()
    return encode
