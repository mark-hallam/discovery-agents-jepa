# IDEA: Use meaning-preserving views from handwriting OCR (Simard-style elastic + small affine distortions, light masking) instead of heavy patch dropout, and predict the embedding of the clean full image (exactly the input seen at encode time) from the distorted view, removing the train/test input mismatch of the baseline.
# TAGS: views, data-use, masking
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

def distorted_view(x, gen):
    B = x.shape[0]
    img = x.view(B, 1, 8, 8)
    ang = (torch.rand(B, generator=gen) - 0.5) * 2 * math.radians(12)
    sc = 1 + (torch.rand(B, generator=gen) - 0.5) * 0.2
    sh = (torch.rand(B, generator=gen) - 0.5) * 0.3
    tr = (torch.rand(B, 2, generator=gen) - 0.5) * 0.5  # up to ~1 pixel
    c, s = torch.cos(ang), torch.sin(ang)
    theta = torch.zeros(B, 2, 3)
    theta[:, 0, 0] = c / sc; theta[:, 0, 1] = -s / sc + sh; theta[:, 0, 2] = tr[:, 0]
    theta[:, 1, 0] = s / sc; theta[:, 1, 1] = c / sc; theta[:, 1, 2] = tr[:, 1]
    grid = F.affine_grid(theta, (B, 1, 8, 8), align_corners=False)
    # smooth elastic displacement field: coarse 3x3 noise upsampled to 8x8
    disp = (torch.rand(B, 2, 3, 3, generator=gen) - 0.5) * 0.3
    disp = F.interpolate(disp, size=(8, 8), mode='bilinear', align_corners=True).permute(0, 2, 3, 1)
    img = F.grid_sample(img, grid + disp, mode='bilinear', padding_mode='zeros', align_corners=False)
    img = img * (0.8 + 0.4 * torch.rand(B, 1, 1, 1, generator=gen))  # ink intensity jitter
    img = img.clamp(0, 1)
    keep = (torch.rand(B, 16, generator=gen).argsort(1) >= 2).float()  # drop 2 of 16 patches
    mask = keep.view(B, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3)
    return torch.cat([(img * mask).reshape(B, 64), mask.reshape(B, 64)], 1)

def clean_view(x):
    return torch.cat([x, torch.ones_like(x)], 1)

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
    def forward(self, v): return self.net(v)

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
        za, zb, zc = enc(distorted_view(b, gen)), enc(distorted_view(b, gen)), enc(clean_view(b))
        # predict the clean-image latent from each distorted view, and distorted views from each other
        loss_pred = F.mse_loss(pred(za), zc) + F.mse_loss(pred(zb), zc) + 0.5 * F.mse_loss(pred(za), zb)
        loss = (1 - lam) * loss_pred + lam * (sigreg(za) + sigreg(zb) + sigreg(zc)) / 3
        opt.zero_grad(); loss.backward(); opt.step()
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(np.asarray(Xnp, dtype=np.float32))
            return enc(clean_view(x)).numpy()
    return encode
