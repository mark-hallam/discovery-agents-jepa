# IDEA: Drop the assumption that the encoder should be an MLP on the flattened 64 pixels: every round-1 encoder had to learn locality and translation structure from 1,300 images in 30 s. Use a small conv encoder (2-channel image+mask input, 3x3 convs, stride-2, then MLP head to 16-d; weight sharing from signal processing), trained as a clean-image-target JEPA with a first-two-moment regularizer (the two best round-1 objective fixes), so the prior does the invariance work and the JEPA loss spends its 16 dims on shape.
# TAGS: architecture, target-encoder, regularizer
import time, numpy as np, torch, torch.nn as nn, torch.nn.functional as F

EMB_DIM = 16

def make_view(x, gen, n_drop=4):
    # per-sample random shift (up to 1 px) and per-sample drop of n_drop of 16 2x2 patches
    B = x.shape[0]
    img = F.pad(x.view(B, 1, 8, 8), (1, 1, 1, 1))
    crops = F.unfold(img, 8).transpose(1, 2)            # (B, 9, 64)
    idx = torch.randint(0, 9, (B,), generator=gen)
    img = crops[torch.arange(B), idx]
    order = torch.rand(B, 16, generator=gen).argsort(1)
    keep = torch.ones(B, 16); keep.scatter_(1, order[:, :n_drop], 0.)
    mask = keep.view(B, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3).reshape(B, 64)
    return torch.cat([img * mask, mask], 1), keep

def clean_view(x):
    return torch.cat([x, torch.ones_like(x)], 1)

def moment_reg(z):
    # whitening constraint on first two moments: unit std per dim (hinge), zero off-diagonal covariance, zero mean
    zc = z - z.mean(0)
    std = torch.sqrt(zc.var(0) + 1e-4)
    var_l = F.relu(1.0 - std).mean()
    C = (zc.T @ zc) / (z.shape[0] - 1)
    off = C - torch.diag(torch.diag(C))
    cov_l = (off ** 2).sum() / z.shape[1]
    return var_l + cov_l + (z.mean(0) ** 2).mean()

class Encoder(nn.Module):
    # input v = [pixels(64), mask(64)] -> 2-channel 8x8 image; ~111k parameters
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv2d(2, 24, 3, padding=1), nn.GELU(),
                                  nn.Conv2d(24, 48, 3, stride=2, padding=1), nn.GELU())
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(48 * 16, 128), nn.GELU(), nn.Linear(128, EMB_DIM))
    def forward(self, v):
        return self.head(self.conv(v.view(-1, 2, 8, 8)))

def train(X, seed, time_budget_s):
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder()
    pred = nn.Sequential(nn.Linear(EMB_DIM + 16, 128), nn.GELU(), nn.Linear(128, EMB_DIM))  # conditioned on hidden-patch map
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X.astype(np.float32)); t0 = time.time(); steps = 0
    while True:
        el = time.time() - t0
        if el + 3 * el / max(steps, 1) > time_budget_s * 0.8: break
        steps += 1
        b = Xt[torch.randint(0, len(Xt), (256,), generator=gen)]
        n_drop = int(torch.randint(2, 7, (1,), generator=gen))
        va, keep = make_view(b, gen, n_drop)
        za = enc(va); zc = enc(clean_view(b))
        loss_pred = F.mse_loss(pred(torch.cat([za, 1 - keep], 1)), zc)
        loss = loss_pred + moment_reg(zc) + moment_reg(za)
        opt.zero_grad(); loss.backward(); opt.step()
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32))
            return enc(clean_view(x)).numpy()
    return encode
