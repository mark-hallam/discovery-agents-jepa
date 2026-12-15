# b215 round 2 notes

The round 1 archive shows one clear lesson: masked views predicting the CLEAN image's (EMA) embedding beat symmetric view-to-view prediction (0.83 to 0.84 vs 0.80). Nearest-neighbour targets and projector heads did not help. All three candidates keep the clean-target EMA setup from b180_c1 and add one different idea each.

- c1 (deep targets): the 16-d code must predict the teacher's standardised 512-d hidden latents of the clean image. The aim is to push the code toward keeping as much information as possible, the way PCA does, while staying a JEPA.
- c2 (deformation views): affine warps (rotation, scale, shear, sub-pixel shift) plus a stroke gamma. These are closer to real writer-to-writer variation than 1-pixel shifts.
- c3 (prototype codes): DINO-style teacher soft assignments over 40 prototypes as an extra latent target, to encourage the space to form clusters.

Dropped: conv encoder (0.73 in round 1), wider projector (0.72 to 0.79), more neighbour mining, bigger encoder (too few steps on one CPU), and a denoising target (too close to pixel reconstruction).

The smoke runs took about 6 s for a 3 s budget because the machine was busy (load average around 12 on 4 cores).
