# IDEA: Add an EMA target encoder (stop-grad, BYOL/I-JEPA practice) that embeds a lightly masked target view while the online encoder sees a harder context view; SIGReg stays on the online embeddings as a second, redundant guard against collapse. Also vectorised per-sample views, warmup+cosine LR, grad clipping and a 0.8x time margin for more stable, faster training.
# TAGS: target-encoder, optimisation, masking
import time, math, copy, numpy as np, torch, torch.nn as nn, torch.nn.functional as F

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

def make_view(x, gen, n_drop):
    # per-sample random shift (up to 1 px) and per-sample drop of n_drop of 16 2x2 patches (vectorised)
    B = x.shape[0]
    img = F.pad(x.view(B, 1, 8, 8), (1, 1, 1, 1))
    patches = img.unfold(2, 8, 1).unfold(3, 8, 1)          # (B,1,3,3,8,8)
    patches = patches.reshape(B, 9, 8, 8)
    s = torch.randint(0, 9, (B,), generator=gen)
    img = patches[torch.arange(B), s].reshape(B, 1, 8, 8)
    keep = torch.ones(B, 16)
    if n_drop > 0:
        idx = torch.rand(B, 16, generator=gen).argsort(1)[:, :n_drop]
        keep.scatter_(1, idx, 0.0)
    mask = keep.view(B, 1, 4, 4).repeat_interleave(2, 2).repeat_interleave(2, 3)
    img = img * mask
    return torch.cat([img.reshape(B, 64), mask.reshape(B, 64)], 1)

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
    def forward(self, v): return self.net(v)

def train(X, seed, time_budget_s):
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); tgt = copy.deepcopy(enc)
    for p in tgt.parameters(): p.requires_grad_(False)
    pred = nn.Sequential(nn.Linear(EMB_DIM, 128), nn.GELU(), nn.Linear(128, EMB_DIM))
    params = list(enc.parameters()) + list(pred.parameters())
    opt = torch.optim.AdamW(params, lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(np.ascontiguousarray(X, dtype=np.float32)); lam = 0.05
    t0 = time.time(); deadline = time_budget_s * 0.8; steps = 0; max_steps = 4000; warm = 100
    while True:
        el = time.time() - t0
        if el > deadline or steps >= max_steps: break
        frac = max(el / deadline, steps / max_steps)
        lr = 1e-3 * min(1.0, (steps + 1) / warm) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(frac, 1.0))))
        for g in opt.param_groups: g['lr'] = lr
        mom = 0.99 + 0.009 * min(frac, 1.0)
        b = Xt[torch.randint(0, len(Xt), (256,), generator=gen)]
        ctx_a, ctx_b = make_view(b, gen, 4), make_view(b, gen, 4)
        tv_a, tv_b = make_view(b, gen, 1), make_view(b, gen, 1)
        za, zb = enc(ctx_a), enc(ctx_b)
        with torch.no_grad():
            ta, tb = tgt(tv_a), tgt(tv_b)
        loss_pred = F.mse_loss(pred(za), tb) + F.mse_loss(pred(zb), ta)
        loss = (1 - lam) * loss_pred + lam * (sigreg(za) + sigreg(zb)) / 2
        if not torch.isfinite(loss):
            steps += 1; continue
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step(); steps += 1
        with torch.no_grad():
            for po, pt in zip(enc.parameters(), tgt.parameters()):
                pt.mul_(mom).add_(po.detach(), alpha=1 - mom)
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(np.asarray(Xnp, dtype=np.float32))
            v = torch.cat([x, torch.ones_like(x)], 1)
            z = enc(v)
            return torch.nan_to_num(z).numpy()
    return encode
