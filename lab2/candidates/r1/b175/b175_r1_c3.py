# IDEA: I-JEPA-style part-to-part prediction with an EMA target encoder: the context sees a random subset of patches and a mask-conditioned predictor predicts the target encoder's embedding of the complementary (hidden) patches and of the full image; SIGReg is replaced by a VICReg variance+covariance term on the online embeddings.
# TAGS: target-encoder, masking, predictor, regularizer
import time, math, numpy as np, torch, torch.nn as nn, torch.nn.functional as F

EMB_DIM = 16

def shift_bank(Xt):
    # all 9 one-pixel shifts of every image: (9, N, 64). Pure augmentation, nothing fitted.
    img = F.pad(Xt.view(-1, 1, 8, 8), (1, 1, 1, 1))
    return torch.stack([img[:, :, dy:dy + 8, dx:dx + 8].reshape(-1, 64) for dy in range(3) for dx in range(3)])

def rand_shift(bank, idx):
    return bank[torch.randint(0, 9, (len(idx),)), idx]

def patch_keep(B, n_drop_lo, n_drop_hi):
    # (B,16) 0/1 keep vector over the 4x4 grid of 2x2 patches; per-sample number of dropped patches
    rank = torch.rand(B, 16).argsort(1).argsort(1)
    n_drop = torch.randint(n_drop_lo, n_drop_hi + 1, (B, 1))
    return (rank >= n_drop).float()

def to_pix(keep):
    return keep.view(-1, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3).reshape(-1, 64)

def view(img, keep=None):
    m = torch.ones_like(img) if keep is None else to_pix(keep)
    return torch.cat([img * m, m], 1)

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
    def forward(self, v): return self.net(v)

def make_encode(enc):
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32))
            return enc(torch.cat([x, torch.ones_like(x)], 1)).numpy()
    return encode

def set_lr(opt, base, frac):
    lr = base * min(1.0, frac / 0.05) * (0.5 * (1 + math.cos(math.pi * min(frac, 1.0))) * 0.95 + 0.05)
    for g in opt.param_groups: g['lr'] = lr

def vc_reg(z):
    # VICReg-style: keep every dimension's std near 1 and decorrelate dimensions (batch statistics only, inside the loss)
    z = z - z.mean(0)
    std = torch.sqrt(z.var(0) + 1e-4)
    cov = (z.T @ z) / (z.shape[0] - 1)
    off = cov - torch.diag(torch.diag(cov))
    return F.relu(1 - std).mean() + off.pow(2).sum() / z.shape[1]

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    torch.manual_seed(seed)
    enc = Encoder(); tgt = Encoder(); tgt.load_state_dict(enc.state_dict())
    for p in tgt.parameters(): p.requires_grad_(False)
    pred = nn.Sequential(nn.Linear(EMB_DIM + 16, 128), nn.GELU(), nn.Linear(128, 128), nn.GELU(), nn.Linear(128, EMB_DIM))
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=1e-3, weight_decay=1e-4)
    bank = shift_bank(torch.from_numpy(X)); N = bank.shape[1]
    B = 256; t0 = time.time(); T = time_budget_s * 0.85; ones = torch.ones(B, 16)
    while True:
        el = time.time() - t0
        if el >= T: break
        frac = el / T; set_lr(opt, 1e-3, frac)
        idx = torch.randint(0, N, (B,))
        img = rand_shift(bank, idx)
        keep = patch_keep(B, 6, 10)                     # context keeps 6-10 of 16 patches
        zc = enc(view(img, keep))
        zf = enc(view(img))                             # online embedding of the full image
        with torch.no_grad():
            t_comp = tgt(view(img, 1 - keep))           # hidden part of the same image
            t_full = tgt(view(rand_shift(bank, idx)))   # full image, different shift
        loss_pred = (F.mse_loss(pred(torch.cat([zc, 1 - keep], 1)), t_comp)
                     + F.mse_loss(pred(torch.cat([zc, ones], 1)), t_full)
                     + F.mse_loss(pred(torch.cat([zf, ones], 1)), t_full))
        loss = loss_pred + 1.0 * (vc_reg(zc) + vc_reg(zf)) / 2
        opt.zero_grad(); loss.backward(); opt.step()
        m = 1 - (1 - 0.98) * (0.5 * (1 + math.cos(math.pi * min(frac, 1.0))))   # momentum 0.98 -> 1.0
        with torch.no_grad():
            for pt, p in zip(tgt.parameters(), enc.parameters()): pt.mul_(m).add_(p, alpha=1 - m)
    return make_encode(enc)
