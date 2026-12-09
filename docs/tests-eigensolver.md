# Eigensolver replacement test inventory

The Stage a baseline runs on the cyclic Jacobi implementation in 0.4.1. `src/linalg/baseline.rs` checks independent eigenvalue references, reconstruction, orthogonality, residuals, and gap-aware projectors. The same suite runs under default and serial features. `make test-eigen-parity` also compares the raw eigenpair digest between builds.

## Pinned to 0.4.1

These pre-existing tests contain exact output assertions (X) or progress assertions (P) to review at the stage shown. Retain the estimator and observer contracts in each test when changing any Jacobi-specific assertion.

| Type | File and test | Contract and review stage |
| --- | --- | --- |
| X | `src/linalg.rs` · `zero_matrix_is_trivially_diagonal`, `descending_orders_eigenpairs` | Exact diagonal cases and paired coordinate axes. At Stage c, preserve the exact eigenpairs. Review signed axes and raw ordering with the solver's canonical ordering rules. |
| X | `tests/kernel_pca_reference.rs` · `sklearn_ill_conditioned_linear_kernel_clips_to_zero` | Exact zero for the clipped mode. Keep the cutoff test in Stage c. Any change to this fixture's classification needs evidence from its spectrum. |
| X | `tests/mds.rs` · `one_point_has_zero_embedding`, `repeated_and_constant_points_are_supported_and_extra_modes_are_zero` and `tests/mds_reference.rs` · `multivariatestats_all_zero_distances` | Exact zero outputs on zero-distance cases. Keep through Stage c. |
| X | `tests/pca.rs` · `constant_data_has_zero_finite_variance_and_reconstructs_mean`, `constant_feature_offsets_do_not_destroy_other_features_variance`, `large_representable_translation_preserves_mean_and_covariance` | Exact zero variance and ratios for constant data. The exact means come from centering and are independent of the solver. Keep through Stage c. |
| X | `tests/truncated_svd.rs` · `one_sample_and_one_feature_are_supported`, `fit_transform_agrees_with_transform_and_does_not_mutate_input` | Exact zero centered variance ratio for one observation and exact agreement of entry points. Keep through Stage c. |
| X | `src/projection/umap/spectral.rs` · `components_are_labelled_by_lowest_vertex`, `too_small_a_graph_falls_back_and_says_so` | Component labels come from graph connectivity. The fallback test fixes the embedding outcome for enough or too few nontrivial modes. Review the fallback path at Stage b1. Keep the label assertion. |
| P | `tests/progress.rs` · `eigensolver_estimators_report_one_segment_per_sweep`, `neighbour_embeddings_report_their_phases` | Jacobi sweep sizes, totals, and counts across callers. Review the sizes at Stage b1 for deflated operators. Update sweep-specific expectations with the new progress contract at Stage c. |
| P | `tests/progress.rs` · `gram_matrix_rows_of_more_than_one_block_are_counted`, `neighbour_graph_rows_of_more_than_one_block_are_counted`, `a_stopped_isomap_is_interrupted_at_every_checkpoint_never_an_mds_error`, `a_stop_inside_a_nested_solver_is_never_taken_for_a_failure` | Eigensolver entry placement and nested route coverage. Keep every-event interruption and review exact totals and check positions at Stage c. |
| P | `src/progress/tests.rs` · `a_stop_in_a_nested_solver_is_never_a_fallback`, `phase_names_are_the_shared_vocabulary`, `some_fits_send_no_events_and_ceilings_need_not_be_reached` | Keep the shared phase names and interruption behavior. Review eigensolver event presence, order, and the zero-work path at Stage c. |
| P | `bindings/python/tests/test_progress.py` · `test_progress_is_frozen_and_not_constructible` | PCA's first event has phase `eigensolver`, `step=0` and `total_kind="exact"`. Review the first event's contract at Stage c. |

Stage b2 owns the shared sign convention. Review the signed reference assertions in `tests/pca_reference.rs`, `tests/truncated_svd_reference.rs`, `tests/ppca_reference.rs`, `tests/kernel_pca_reference.rs`, and the signed PaCMAP outputs when it lands. Stage a's projector tests allow arbitrary basis choices within clustered eigenspaces.

## Stage a estimator cutoffs

| Estimator | Coverage on Jacobi | Remaining scope |
| --- | --- | --- |
| Kernel PCA | `tests/eigen_thresholds.rs` tests rank and embedding geometry above and below the positive cutoff of `1e-12 * max(abs(eigenvalues))`. | Supported kernels are PSD in exact arithmetic. Testing a materially indefinite centered Gram reliably requires a test injection seam. The `1e-14` negative floor cannot dominate on an exactly solved nonzero symmetric Gram after normalization by its maximum absolute entry, because its spectral radius is at least 1. A zero Gram has no negative mode. |
| Classical MDS and Isomap | `tests/eigen_thresholds.rs` exercises the MDS cutoff `64 * eps * n * lambda_max` through Euclidean points. It checks the raw spectrum and the retained or zero embedding coordinate. Isomap uses the same MDS path after computing shortest paths. | Isomap continues to cover the shortest-path inputs separately. |
| PCA and Truncated SVD | `tests/eigen_thresholds.rs` checks that a tiny positive covariance or Gram mode is retained beside an exact zero and tests reconstruction with all components requested. | A negative Gram eigenvalue would be a rounding artifact or require injection. Test deliberate negative input to the clipping branch when an injection seam is available. |
| PPCA | `src/projection/pca/ppca.rs` tests both sides of `max(n,d) * eps * lambda_max` in the closed form, its inverse transform, the EM loading drop, and the reconstruction pseudo-inverse. | The EM boundary test controls the spectrum at finalization. It does not depend on an optimizer converging to a particular nearly noise-level mode. |

## Staged activation

- **Stage b1** introduces trivial-mode deflation on Jacobi. Activate tests for the known null mode, disconnected components, all-isolated fallback, and dense/sparse subspace agreement with those changes.
- **Stage b2** introduces the shared sign rule on Jacobi. Activate tests of the pivot and tie rule with that change.
- **Stage c** activates `an_infinite_entry_is_an_error`, which fails on Jacobi, and adds typed `NonFinite` tests, convergence-failure injection, ordering, progress totals, and extreme-scale cases covering subnormal output rounding. The baseline already checks row-major and column-major input and detects a transposed eigenvector matrix. Review the marked `known_jacobi_limitation_a_tiny_eigenvalue_is_read_off_the_diagonal` assertion under the replacement's numerical contract. `eigen_digest_for_feature_parity` is run by Make and CI. `report_margins` is an optional diagnostic.
