# PaCMAP test provenance and numerical contracts

Primary sources:
- Wang, Huang, Rudin and Shaposhnik (2021), [PaCMAP paper](https://www.jmlr.org/papers/v22/20-1061.html), definitions of neighbor, mid-near and further pairs and the three-phase loss.
- Authors' [reference implementation](https://github.com/YingfanWang/PaCMAP/blob/master/source/pacmap/pacmap.py), functions `sample_neighbors_pair`, `sample_MN_pair`, `sample_FP_pair`, `scale_dist`, `find_weight`, `pacmap_grad`, `update_embedding_adam`.

The tests were written against these contracts before implementing the crate. Numerical constants are independently derived: at squared embedding separation 4 the shifted distance is 5, so the unweighted losses are 5/15, 5/10005 and 1/6. Gradient multipliers are 20/225, 20000/10005² and -2/36. Central finite differences verify each class with nonunit weights. The schedule checks first-phase interpolation 1000→3, second-phase weights (3,3,1), and final weights (1,0,1).

Pair invariants require exact self exclusion, uniqueness within each point/class, further-pair exclusion of neighbors, counts with rounding and availability clamping, reproducible seed behavior, and invariance to translation/reflection/uniform input scaling. Generated small clouds and explicit tiny/duplicate fixtures guard against rejection-sampling hangs. Finite extremes must not silently turn nonconstant data into ties. Validation includes nonfinite data, optimizer parameters and output divergence. A three-blob quality fixture complements algebraic tests.

Implementation contract: exact Euclidean nearest neighbors with local density scaling, second-closest of six randomly sampled candidates for mid-near pairs (use the available count below six), and uniform nonneighbor further sampling without replacement. Neighbor count clamps to n-1, pair ratios round to nearest integer and clamp to available choices. Unlike a rejection loop, bounded candidate sampling supports tiny inputs. Random initialization is a supported PaCMAP initialization; the seed uses ChaCha8 and is not expected to reproduce NumPy's exact coordinate path. Pair diagnostics and scalar loss helpers permit direct downstream numerical audits. Public iteration counts specify the three phases, default [100,100,250].

This suite does not claim bitwise equivalence to the Python implementation: Python uses float32, approximate neighbors and a different RNG. It establishes the same objective, schedule and pair-selection rules with exact-neighbor and finite-small-input conventions stated explicitly.
