# IDEA: Prevent collapse by discrimination instead of by matching a marginal distribution: the predictor's output from a masked view must identify the clean image's latent among the batch (contrastive predictive coding / noise-contrastive estimation), plus the usual MSE latent prediction. A 10-shot probe needs instance-separated, class-clustered embeddings, which NCE produces directly while SIGReg actively penalises clusters.
# TAGS: objective, regularizer, target-encoder, predictor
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

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, EMB_DIM))
    def forward(self, v): return self.net(v)

class MaskPred(nn.Module):
    # predicts the clean-image latent from a masked view's latent, told which patches were hidden
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(EMB_DIM + 16, 128), nn.GELU(), nn.Linear(128, EMB_DIM))
    def forward(self, z, keep): return self.net(torch.cat([z, 1 - keep], 1))

def train(X, seed, time_budget_s):
    """X: (N, 64) float32 unlabeled images in [0,1]. Return encode(np (M,64)) -> np (M, <=16)."""
    t0 = time.time()
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    enc = Encoder(); pm = MaskPred()
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pm.parameters()), lr=1e-3, weight_decay=1e-4)
    Xt = torch.from_numpy(np.asarray(X, dtype=np.float32)); N = len(Xt); steps = 0
    tau = 0.2; lab = torch.arange(256)
    while True:
        el = time.time() - t0
        if el + 3 * el / max(steps, 1) > time_budget_s * 0.8: break
        steps += 1
        b = Xt[torch.randint(0, N, (256,), generator=gen)]
        n_drop = int(torch.randint(2, 8, (1,), generator=gen))
        va, ka = make_view(b, gen, n_drop); vb, kb = make_view(b, gen, n_drop)
        za, zb, zc = enc(va), enc(vb), enc(clean_view(b))
        pa, pb = pm(za, ka), pm(zb, kb)
        tc = F.normalize(zc, dim=1)
        # CPC: predicted latent must pick out its own clean-image latent among the batch (both directions)
        nce = 0.
        for p in (pa, pb):
            logits = F.normalize(p, dim=1) @ tc.T / tau
            nce = nce + F.cross_entropy(logits, lab) + F.cross_entropy(logits.T, lab)
        # direct latent regression on the sphere, and keep the norm near 1 so encode() output matches
        mse = F.mse_loss(F.normalize(pa, dim=1), tc) + F.mse_loss(F.normalize(pb, dim=1), tc)
        norm_l = ((zc.norm(dim=1) - 1) ** 2).mean()
        loss = 0.25 * nce + 4.0 * mse + 0.1 * norm_l
        opt.zero_grad(); loss.backward(); opt.step()
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            z = enc(clean_view(torch.from_numpy(np.asarray(Xnp, dtype=np.float32))))
            return F.normalize(z, dim=1).numpy()
    return encode
