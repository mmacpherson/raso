# t-SNE test provenance

## Reference suite (`tests/tsne_reference.rs`)

Cases ported from scikit-learn 1.9.1 and openTSNE 1.0.4 (both BSD-3-Clause); see `THIRD_PARTY_NOTICES`. Fixtures come from `tests/fixtures/generate/tsne.py`.

Joint probabilities (`tests/fixtures/tsne/`): Euclidean, Manhattan, cosine, large-scale and duplicated-row inputs from scikit-learn's `_joint_probabilities`, openTSNE with all n - 1 neighbours, and an independent NumPy bisection run far past either library's stopping rule. raso and openTSNE stop each bandwidth search at 1e-8 in entropy, scikit-learn at 1e-5. Every run of every fixture is compared, both relative to the largest probability and entry by entry (above a 1e-10 floor):

| against | of the largest probability | entrywise | worst measured |
|---|---|---|---|
| converged solution | 1e-7 | 1e-7 | 9.8e-9, 4.5e-9 |
| openTSNE | 1e-6 | 1e-6 | 1.6e-8, 6.7e-8 |
| scikit-learn | 2e-5 | 2e-3 | 1.1e-5, 1.1e-3 |

The four exceptions are reference faults, asserted by their own tests: openTSNE at perplexity 2 on the three Gaussian inputs is 2% to 14% of the largest probability from the converged solution, and scikit-learn on duplicated rows at perplexity 3 is 8% from it. There, nine of the twenty rows cannot reach that perplexity (the eight copies, and one row whose nearest neighbours are all eight of them), so their bandwidth searches run to the iteration cap. (An earlier note here and in review counted eight such rows, and 36; nine is the count, over 280 row searches across all fixtures.)

Embedding quality (`tests/fixtures/quality/`): trustworthiness, 10-nearest-neighbour preservation and final KL divergence against scikit-learn `method="exact"` with raso's default optimiser settings and a random start. Margin rule, fixed before raso values were computed: the mean of 10 raso seeds within one observed range (max minus min over 20 reference seeds) of the reference mean. Quality has one reference (scikit-learn); openTSNE cross-checks the affinities only.

| Behaviour | Status | Conversion or note |
|---|---|---|
| Joint probabilities against the converged solution and openTSNE | matches reference |  |
| Joint probabilities against scikit-learn | intended difference | Its 1e-5 stop; small entries differ up to 1.1e-3 relative |
| openTSNE at perplexity 2; scikit-learn on duplicates at unattainable perplexity | intended difference (reference fault) | raso follows the converged solution |
| Embedding quality and KL divergence | matches reference |  |
| Early-exaggeration length (250); KL not rising from 300 to 350 iterations | matches reference | `early_exaggeration_iter(n_iter / 4)` gives raso 0.3's schedule |
| Uniform grid, including upstream's rerun from the result | matches reference | Rerun through `initial_embedding` |
| Velocity and gains across the end of early exaggeration | intended difference from scikit-learn alone | raso carries them, as van der Maaten's implementations and openTSNE do |
| Supplied start whose squared distances overflow | raso contract | Returns `NumericalOverflow`, or the exact divergence; the start is never rescaled |
| Zero vector under cosine distance | intended difference | Shared convention |

Not ported: Barnes-Hut and FFT gradients, internal gradient and bandwidth-search cases, precomputed and sparse input, verbosity, transform.
