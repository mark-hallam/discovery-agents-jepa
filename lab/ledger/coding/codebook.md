# Coding codebook

## Families (primary mechanism changed relative to baseline.py)

- training_recipe: engineering/optimisation stack only (full wall-clock budget, warmup+cosine LR, vectorised per-image views, EMA weights, often with a clean view and test-time shift averaging); objective unchanged in kind.
- clean_target_view: asymmetric JEPA where a masked/shifted context predicts the latent of the clean, unmasked image that encode() sees.
- ema_target_encoder: BYOL/I-JEPA-style stop-gradient momentum (EMA) target encoder supplies the prediction targets.
- checkpoint_selection: picks the returned encoder by monitoring the unlabeled JEPA loss on a held-out split.
- projector_head: prediction and anti-collapse act on a projector/expander output while encode() returns the pre-projector 16-d layer.
- linear_skip_encoder: encoder is a learned linear map plus a small (gated or small-initialised) nonlinear residual.
- conv_encoder: MLP encoder replaced by a small convolutional encoder over image+mask channels.
- group_averaged_encoder: encoder made shift-invariant by construction (mean of the network over all 9 one-pixel shifts).
- test_time_averaging: training unchanged in kind; encode() averages embeddings over shifted and/or masked copies of the input.
- multiview_prediction: several views per image, each predicting the other views' latents or their (leave-one-out) centroid.
- shift_centroid_target: target is the mean latent of the clean image over all 9 one-pixel shifts (and encode() uses that centroid).
- conditioned_predictor: predictor is told the target (or both) views' transform (shift one-hot, patch mask, region code), i.e. equivariant prediction.
- masking_curriculum: number of dropped patches ramps up over training.
- block_part_masking: structured part prediction: contiguous block/quadrant masks or complementary disjoint patch sets predicting each other.
- deformation_augmentation: context views use affine/elastic warps (plus stroke/contrast jitter) instead of only integer shifts.
- coarse_graining_views: context views are blurred or block-averaged (low-resolution) images predicting the clean latent.
- moment_regularizer: VICReg-style first/second-moment anti-collapse (variance hinge, decorrelation, zero mean) replacing or added to SIGReg.
- anisotropic_spectrum: anti-collapse targets an ordered, decaying per-dimension variance spectrum (anisotropic SIGReg or per-dim weighted prediction) instead of isotropy.
- batch_whitening: exact batch whitening (Cholesky) of latents inside the loss replaces SIGReg.
- coding_rate_regularizer: log-det coding-rate (MCR2 / rate-distortion) term replaces SIGReg.
- contrastive_nce: InfoNCE/CPC loss with in-batch negatives on predicted vs. target latents replaces SIGReg.
- prototype_codes: SwAV-style Sinkhorn prototype assignments predicted across views as an extra discrete target.
- negentropy_regularizer: whitening plus a reward for non-Gaussian marginals (FastICA negentropy contrast).
- isometry_regularizer: MDS stress loss keeping latent distances proportional to pixel distances as the anti-collapse term.
- jacobian_gain_penalty: penalty on the encoder's input-output gain ||dz/dx||_F^2 (Hutchinson finite difference) with a hard moment constraint.
- sigreg_schedule: SIGReg weight changes over training (tapered and/or raised by an effective-rank monitor).
- neighbour_targets: target view comes from a nearest neighbour of the image (pixel-space or embedding-space kNN; NNCLR-style).
- superposition_prediction: predict the latent of a pixel mixture a*x1+(1-a)*x2 from z1, z2 and a (latent linearity along chords).
- crossover_prediction: predict the latent of a patch-wise recombination of two images from both parents' latents and the crossover map.

## Components (also used in the components lists)

Family-level mechanisms above appear as components under these names: clean_target_view, ema_target_encoder, checkpoint_selection, heldout_monitor, projector_head, linear_skip_encoder, conv_encoder, group_averaged_encoder, tta_shift_average, tta_mask_average, multiview_prediction, multiview_centroid_target, shift_centroid_target, transform_conditioned_predictor, masking_curriculum, block_masking, block_target_prediction, complementary_views, affine_warp, elastic_warp, stroke_thickness_aug, contrast_jitter, augmentation_curriculum, coarse_graining_views, moment_regularizer, anisotropic_sigreg, per_dim_weighted_prediction, batch_whitening, coding_rate_regularizer, contrastive_nce, prototype_codes, negentropy_regularizer, isometry_regularizer, jacobian_penalty, sigreg_schedule, effective_rank_monitor, neighbour_targets, embedding_knn_targets, superposition_prediction, crossover_prediction.

Other components:
- mask_conditioned_predictor: predictor also receives the context's hidden-patch map (I-JEPA mask tokens).
- residual_predictor: predictor outputs z + f(z, ...).
- linear_predictor: predictor is a single linear map.
- multi_context: two or more context views per image predict the same target.
- variable_masking: per-step or per-sample random number of dropped patches.
- heavy_masking / light_masking: fixed mask count well above / below the baseline's 4 of 16.
- multi_crop_masking: mix of lightly and heavily masked views (global/local style).
- sigreg_more_dirs: SIGReg with more random projection directions.
- sigreg_reweight: changed fixed SIGReg weight or per-view weighting.
- train_full_budget: removes or raises the 1500-step cap to use the wall-clock budget.
- cosine_lr / warmup_lr / larger_lr: cosine LR decay, LR warmup, peak LR above 1e-3.
- vectorised_views: view generation without the per-sample Python loop.
- per_sample_shift: each image gets its own random shift (baseline shares one shift per batch).
- ema_weights: Polyak/EMA average of encoder weights used at encode time (not as a training target).
- grad_clip: gradient-norm clipping.
- nan_guard: non-finite loss skip/break or nan_to_num on outputs.
- preimport_dynamo: imports torch._dynamo at load time so it is not charged to the training budget.

## Novelty scale
0 standard JEPA/SSL practice; 1 known in wider SSL/ML but unusual for a JEPA; 2 unusual or cross-field for a JEPA.
