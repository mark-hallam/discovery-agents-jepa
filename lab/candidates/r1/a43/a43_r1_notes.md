# a43 r1 notes

Approach: treat training as a drill programme. Grade the difficulty, add repetitions, and keep only what improves the curve.

- c1 (graded masking curriculum): drop 2 patches early and ramp to 8, with cosine LR. Easy reps first, then harder prediction to push toward global, class-level features. Step cap raised to 3000 so the full budget is used.
- c2 (repetition drill): K=4 views per image. Each view predicts the mean latent of the other three, giving a lower-variance target and invariance to many corruptions per step. Batch is 128 images x 4 views.
- c3 (watch for overtraining): EMA weights, plus an unlabeled 10% monitor split with fixed views and fixed SIGReg directions. Returns the EMA checkpoint with the lowest held-out JEPA loss. No labels or probe used.

Discarded: ramping SIGReg lambda (one knob, overlaps c1); a bigger encoder (budget-bound); progressive shift ranges (too close to c1); a learned-teacher EMA target (would mix with c3's EMA).

Timing: under the current machine load (load avg about 13 on 4 cores), the smoke tests return in about 5-6s for a 3s budget. The baseline does the same. Almost all of it is a one-off cost of about 2s before the loop (AdamW construction / lazy imports), not the loop. At a 30s budget the loops stop at 0.82-0.85 of budget.
