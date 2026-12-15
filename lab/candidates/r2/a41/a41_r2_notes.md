# a41 round 2 notes

Round 1 showed steady gains come from tending the run (full budget, cosine LR, EMA) and from matching training inputs to the clean encode() input; multi-view mean targets and heavy anti-collapse extras did not thrive, so I pruned them.

- c1: graft the three best stepping stones (patient schedule + EMA, clean target view with growing mask curriculum, 9-shift averaged encode). Low risk, likely a few points.
- c2: change the soil, not the gardening: a small conv encoder (image+mask channels) whose locality and weight sharing fit shifts and 2x2 patch masks. Sized to keep ~800 steps in budget; LR 1.5e-3.
- c3: the biggest swing. NNCLR-style pairing: target view is sometimes a masked view of a shift-tolerant pixel nearest neighbour (computed once from X, used only to pair views; embedding still fully learned, loss still latent prediction). Pulls same-digit images together. Possible rule question: is a neighbour image a "view"? Standard same-image view pairs remain in the loss.

Discarded: per-pixel standardisation (too close to fitting a transform on X), checkpoint selection by held-out JEPA loss (r1 lost), bigger SIGReg/VICReg stacks (r1 lost), more views per image (r1 lost).
