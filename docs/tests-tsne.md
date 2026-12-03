# t-SNE test provenance

## Reference suite (`tests/tsne_reference.rs`)

Cases ported from scikit-learn 1.9.1 and openTSNE 1.0.4 (both BSD-3-Clause); see `THIRD_PARTY_NOTICES`. Fixtures come from `tests/fixtures/generate/tsne.py`.

Joint probabilities (`tests/fixtures/tsne/`): Euclidean, Manhattan, cosine, large-scale and duplicated-row inputs from scikit-learn's `_joint_probabilities`, openTSNE with all n - 1 neighbours, and an independent NumPy bisection run far past either library's stopping rule. Two comparisons are made:

- elementwise at 1e-4 relative (the tolerance first chosen). raso and scikit-learn both stop bisecting at 1e-5 in entropy, which leaves small entries up to 7e-4 apart, and openTSNE and scikit-learn each fail on one case below. Failing combinations are ignored with expectations unchanged.
- every entry within 2e-5 of the largest probability. This was added after seeing those failures. raso meets it against the converged solution on every case.

Reference problems: openTSNE at perplexity 2 is up to 14% of the largest probability from the converged solution; scikit-learn on duplicated rows with an unattainable perplexity is 8% from it.

Embedding quality (`tests/fixtures/quality/`): trustworthiness, 10-nearest-neighbour preservation and final KL divergence against scikit-learn `method="exact"` with raso's default optimiser settings and a random start. Margin rule, fixed before raso values were computed: the mean of 10 raso seeds within one observed range (max minus min over 20 reference seeds) of the reference mean.

Ignored divergence: KL divergence is not monotone over 250, 300 and 350 iterations, because raso's early exaggeration lasts `min(n_iter / 4, 250)` iterations where scikit-learn and openTSNE use 250.

Not ported: Barnes-Hut and FFT gradients, internal gradient and bandwidth-search cases, precomputed and sparse input, initial embeddings, verbosity, transform.
