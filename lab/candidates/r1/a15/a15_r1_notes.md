# a15 r1 notes (method: budget audit)

Profiling the baseline (one thread): a step costs ~15 ms, of which ~6 ms is view generation (a per-sample Python loop calling randperm). The 1500-step cap ends training near 22 s of a 30 s budget. Also, AdamW construction and first torch calls cost about 1 s before the baseline starts its clock, so all three candidates start the clock at train() entry and stop early using a running per-step time estimate.

- c1: vectorised views (per-sample shifts) and no step cap, with the whole budget spent under warmup plus a time-based cosine LR. Pure reallocation of waste into steps.
- c2: same encoder passes per step, regrouped as 1 clean + 3 masked views of 128 images. Masked views predict the clean latent, which fixes the train/encode mismatch (encode sees unmasked input).
- c3: spends compute at encode time: average over 9 one-pixel shifts, blended with the centred view.

Thrown away: a bigger encoder (it costs steps and the run is already step-limited), more SIGReg directions (cheap but unlikely to matter), EMA target encoder (memory and steps for an uncertain gain with SIGReg), and tuning lam alone (a setting, not an idea).
Caveat: the machine was heavily loaded during the smoke tests (load ~10 on 4 cores), so the step counts here understate what the verifier will see.
