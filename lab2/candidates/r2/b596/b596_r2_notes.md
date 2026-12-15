# b596 round 2 notes

Observations from round 1: the only shape-free regulariser (coding rate, 0.877) won; clean-image anchors and neighbour (kin) targets each helped (0.84-0.86); a near-linear encoder was competitive (0.851). Mechanism guess: SIGReg's Gaussian target selects against cluster structure, and per-image invariance alone selects for instance detail.

- c1: coding rate + kin-selection targets + clean anchor. Combines the two strongest selection changes.
- c2: deterministic annealing (statistical physics) of eps^2 in the coding rate, on a linear-plus-small-correction encoder with a linear predictor. Coarse, highly predictable directions open first; finer ones later via phase transitions.
- c3: "guard cell" / guillotine head. Loss and regulariser act on a 32-d head; the probe reads the 16-d bottleneck beneath it, which should hold less augmentation-specific invariance.

Discarded: multi-hypothesis winner-take-all predictors (no clear link to a linear probe); per-group MCR2 compression of kin groups (duplicates c1); more SIGReg weight tuning (pushes harder, does not change what is selected); test-time view averaging (scored 0.810 in round 1).

Process note: smoke shows about 1 to 3 s of one-off warm-up outside the loop. So T is 0.75 x budget.
