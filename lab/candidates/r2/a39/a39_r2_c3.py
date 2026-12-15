# IDEA: JEPA as Laplacian eigenmaps (spectral graph theory): from a masked+shifted view of x, predict the CLEAN latent of x or of one of its 5 nearest pixel-space neighbours, under a moment-only (whitening) constraint. Smoothness over the kNN graph + covariance=I is exactly the Laplacian-eigenmap objective, whose solutions are cluster-indicator-like; round-1 neighbour targets failed, we think, because SIGReg forbids the multi-modal clusters that graph smoothing produces.
# TAGS: data-use, regularizer, views, objective
import time, numpy as np, torch, torch.nn as nn, torch.nn.functional as F

EMB_DIM = 16
K_NN = 5

def moment_reg(z):
    zc = z - z.mean(0)
    std = torch.sqrt(zc.var(0) + 1e-4)
    var_l = F.relu(1.0 - std).mean()
    C = (zc.T @ zc) / (z.shape[0] - 1)
    off = C - torch.diag(torch.diag(C))
    return var_l + (off ** 2).sum() / z.shape[1] + (z.mean(0) ** 2).mean()

def make_view(x, gen, n_drop=4):
    B = x.shape[0]
    img = F.pad(x.view(B, 1, 8, 8), (1, 1, 1, 1))
    crops = F.unfold(img, 8).transpose(1, 2)
    img = crops[torch.arange(B), torch.randint(0, 9, (B,), generator=gen)]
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

def train(X, seed, time_budget_s):
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    Xt = torch.from_numpy(np.asarray(X, dtype=np.float32)); N = len(Xt)
    with torch.no_grad():   # fixed kNN graph in pixel space (used only to pick target views)
        D = torch.cdist(Xt, Xt); D.fill_diagonal_(float('inf'))
        nbrs = D.topk(K_NN, largest=False).indices          # (N, K)
    enc = Encoder()
    pred = nn.Sequential(nn.Linear(EMB_DIM + 16 + 1, 128), nn.GELU(), nn.Linear(128, EMB_DIM))  # told hidden patches and self/neighbour
    opt = torch.optim.AdamW(list(enc.parameters()) + list(pred.parameters()), lr=1e-3, weight_decay=1e-4)
    t0 = time.time(); steps = 0; B = 256
    while True:
        el = time.time() - t0
        if el + 3 * el / max(steps, 1) > time_budget_s * 0.75: break
        steps += 1
        i = torch.randint(0, N, (B,), generator=gen)
        use_nb = (torch.rand(B, generator=gen) < 0.5)
        j = torch.where(use_nb, nbrs[i, torch.randint(0, K_NN, (B,), generator=gen)], i)
        n_drop = int(torch.randint(2, 7, (1,), generator=gen))
        va, keep = make_view(Xt[i], gen, n_drop)
        za = enc(va); zt = enc(clean_view(Xt[j]))
        p = pred(torch.cat([za, 1 - keep, use_nb.float()[:, None]], 1))
        loss = F.mse_loss(p, zt) + (moment_reg(zt) + moment_reg(za)) / 2
        opt.zero_grad(); loss.backward(); opt.step()
    enc.eval()
    def encode(Xnp):
        with torch.no_grad():
            x = torch.from_numpy(np.asarray(Xnp, dtype=np.float32))
            return enc(clean_view(x)).numpy()
    return encode
