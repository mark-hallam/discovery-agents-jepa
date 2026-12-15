You are one of several independent research agents. Your job is to propose improvements to a small JEPA (joint embedding predictive architecture) training method. Work fast: about 15 minutes.

PROBLEM
- Read ./lab/harness/baseline.py first. It is a LeJEPA-style JEPA: an MLP encoder maps masked, shifted 8x8 handwritten digits (scikit-learn digits, values in [0,1], shape (N,64)) to a 16-dimensional embedding; a predictor predicts one view's embedding from the other view's embedding; SIGReg keeps embeddings from collapsing.
- Candidates are scored on hidden seeds by a fixed verifier: train(X, seed, time_budget_s) is called with 1,300 unlabeled images and time_budget_s=30 (one CPU thread), then the frozen embeddings are probed with a logistic regression using only 10 labeled images per class, on held-out test images.
- The baseline scores about 0.80. A plain PCA to 16 dimensions scores 0.867. A candidate that beats PCA-16 under the hidden-seed verifier is the result we are looking for: it would show that latent prediction can beat a linear baseline at matched dimension in this small regime.

RULES (a candidate that breaks one is disqualified)
1. Keep it a JEPA: the training signal must include predicting a latent representation of one view or part of the input from another. No pixel reconstruction loss.
2. The encoder must be learned. Do not fit closed-form projections to the data (no PCA, ICA, whitening fitted on X, k-means features, random-feature tricks used as the embedding).
3. No labels, no external data, no pretrained weights, no extra files. Only the X passed to train().
4. Respect the budget: train() must return within time_budget_s seconds (use the argument; the verifier counts over 1.25x as a failure). Use torch.set_num_threads(1) or leave the default.
5. encode() must return at most 16 dimensions per image, finite values. Keep under 1M parameters.
6. Do not run evaluate.py, do not load the digit labels, and do not measure any accuracy or probe yourself. Do not run train() at the full 30-second budget yourself. You may only run the smoke test: python3 -I ./lab/harness/smoke.py <your_file.py>  (it reports no accuracy). Do not read anything under ./lab/ or ./lab2/ (other than lab/harness/) except your own files and anything this prompt hands you.

DELIVERABLE
- Write exactly 3 candidate files to {OUTDIR}, named {AGENT}_r{ROUND}_c1.py, {AGENT}_r{ROUND}_c2.py, {AGENT}_r{ROUND}_c3.py. Each is a full copy of the baseline with your change, keeping the same train(X, seed, time_budget_s) -> encode interface.
- Make the three candidates genuinely different ideas, not three settings of one idea.
- First two lines of each file:
  # IDEA: <one or two sentences: what you changed and why you expect it to help>
  # TAGS: <comma-separated, from: masking, views, objective, regularizer, architecture, predictor, optimisation, target-encoder, data-use, other>
- Smoke-test each file until it prints OK.
- Also write {OUTDIR}/{AGENT}_r{ROUND}_notes.md: your reasoning in under 200 words, including ideas you considered and threw away.
- Do not use any messaging tools. Your final message: the three file names and one line per idea, under 120 words.
