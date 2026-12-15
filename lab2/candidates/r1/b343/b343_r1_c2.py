# IDEA: Dense latent prediction through the bottleneck (I-JEPA flavoured): a small conv encoder embeds a masked view to 16-d, and a position-conditioned predictor must predict, from that 16-d vector alone, an EMA target encoder's 4x4 map of local feature tokens for the clean image. This forces the 16 dims to carry spatially complete content rather than only what is invariant between two views; SIGReg on the embedding prevents collapse.
# TAGS: architecture, target-encoder, objective, predictor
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

_AR = torch.arange(8)

def shift(x, gen, max_shift=1):
    # per-sample random shift by up to max_shift pixels (vectorised)
    B = x.shape[0]; m = max_shift
    img = F.pad(x.view(B, 8, 8), (m, m, m, m))
    dx = torch.randint(0, 2 * m + 1, (B,), generator=gen); dy = torch.randint(0, 2 * m + 1, (B,), generator=gen)
    rows = (dy[:, None] + _AR)[:, :, None]; cols = (dx[:, None] + _AR)[:, None, :]
    return img[torch.arange(B)[:, None, None], rows, cols].reshape(B, 64)

def patch_mask(B, n_drop, gen):
    # (B, 64) mask with n_drop of the 16 2x2 patches zeroed, per sample (vectorised)
    rank = torch.rand(B, 16, generator=gen).argsort(1).argsort(1)
    keep = (rank >= n_drop).float()
    return keep.view(B, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3).reshape(B, 64)

def make_view(x, gen, n_drop=4):
    img = shift(x, gen); mask = patch_mask(x.shape[0], n_drop, gen)
    return torch.cat([img * mask, mask], 1)

def clean_view(x, gen=None):
    img = shift(x, gen) if gen is not None else x
    return torch.cat([img, torch.ones_like(img)], 1)

def set_lr(opt, frac, base=1e-3, warm=0.03):
    lr = base * frac / warm if frac < warm else base * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(1.0, (frac - warm) / (1 - warm)))))
    for g in opt.param_groups: g['lr'] = lr
import copy
TOK = 32

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.c1 = nn.Conv2d(2, 32, 3, padding=1); self.c2 = nn.Conv2d(32, 48, 3, stride=2, padding=1)
        self.c3 = nn.Conv2d(48, TOK, 3, padding=1)
        self.head = nn.Sequential(nn.Linear(TOK * 16, 128), nn.GELU(), nn.Linear(128, EMB_DIM))
    def tokens(self, v):
        h = v.view(-1, 2, 8, 8)
        h = F.gelu(self.c1(h)); h = F.gelu(self.c2(h)); h = self.c3(h)          # (B, TOK, 4, 4)
        return h
    def forward(self, v, with_tokens=False):
        h = self.tokens(v); z = self.head(F.gelu(h).flatten(1))
        return (z, h) if with_tokens else z

class DensePredictor(nn.Module):
    def __init__(self):
        super().__init__()
        self.pos = nn.Parameter(torch.randn(16, 32) * 0.1)
        self.net = nn.Sequential(nn.Linear(EMB_DIM + 32, 128), nn.GELU(), nn.Linear(128, 128), nn.GELU(), nn.Linear(128, TOK))
    def forward(self, z):
        B = z.shape[0]
        inp = torch.cat([z[:, None, :].expand(B, 16, EMB_DIM), self.pos[None].expand(B, 16, 32)], -1)
        return self.net(inp)                                                     # (B, 16, TOK)

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    t0 = time.time()  # budget clock starts before model and optimiser set-up
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); pred = DensePredictor()
    tgt = copy.deepcopy(enc)
    for p in tgt.parameters(): p.requires_grad_(False)
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(X); lam = 0.05; horizon = time_budget_s * 0.80
    while True:
        frac = (time.time() - t0) / horizon
        if frac >= 1.0: break
        set_lr(opt, frac)
        b = shift(Xt[torch.randint(0, len(Xt), (128,), generator=gen)], gen)    # same shift for context and target
        with torch.no_grad():
            tok = tgt.tokens(clean_view(b))                                      # (B, TOK, 4, 4) clean-image local latents
            tok = tok.flatten(2).transpose(1, 2)                                 # (B, 16, TOK)
            tok = (tok - tok.mean((0, 1), keepdim=True)) / (tok.std((0, 1), keepdim=True) + 1e-4)
        loss_pred = 0.0; loss_reg = 0.0
        for _ in range(2):
            n_drop = int(torch.randint(3, 8, (1,), generator=gen))
            m = patch_mask(b.shape[0], n_drop, gen)
            z = enc(torch.cat([b * m, m], 1))
            loss_pred = loss_pred + F.smooth_l1_loss(pred(z), tok) / 2
            loss_reg = loss_reg + sigreg(z) / 2
        zc = enc(clean_view(b)); loss_reg = (loss_reg + sigreg(zc)) / 2          # keep clean-input embeddings well-conditioned too
        loss_pred = loss_pred + 0.5 * F.smooth_l1_loss(pred(zc), tok)
        loss = (1 - lam) * loss_pred + lam * loss_reg
        opt.zero_grad(); loss.backward(); opt.step()
        mom = 0.99 + 0.009 * min(1.0, frac)
        with torch.no_grad():
            for pt, po in zip(tgt.parameters(), enc.parameters()): pt.mul_(mom).add_(po.detach(), alpha=1 - mom)
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(Xnp.astype(np.float32))
            return enc(clean_view(x)).numpy()
    return encode
