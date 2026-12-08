#!/usr/bin/env bash
# Regenerate every golden fixture, in dependency order (`make fixtures`).
#
# Usage: regenerate.sh [repository root, default: this checkout]
# Needs uv, R 4.6.2 with the packages `make fixtures-deps` installs, and Julia
# 1.13.4. The Python pins repeat those in each script's header.
set -euo pipefail

here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
cd "${1:-$here/../../..}"
export PYTHONDONTWRITEBYTECODE=1
export R_LIBS_USER="${R_LIBS_USER:-$HOME/raso-fixture-rlib}"
generate=tests/fixtures/generate

py() {
    local script=$1
    shift
    echo "== $script $*"
    uv run --no-project --python 3.12 --with scikit-learn==1.9.1 \
        --with scipy==1.18.1 --with numpy==2.5.5 "$@" python "$generate/$script"
}
pacmap=(--with pacmap==0.9.1 --with faiss-cpu==1.16.0 --with numba==0.68.1)

# Python first: it writes the inputs the R and Julia scripts read.
# The eigensolver baseline (src/linalg/baseline.rs); also runs Rscript and julia as a cross-check.
py eigen.py
for script in pca truncated_svd mds kernel_pca isomap spectral ppca kmeans dbscan; do
    py "$script.py"
done
py gmm.py --with pytest==9.0.2
py agglomerative.py --with fastcluster==1.3.0
py hdbscan_reference.py --with hdbscan==0.8.44
py tsne.py --with openTSNE==1.0.4
py pacmap_reference.py "${pacmap[@]}"
py pacmap_highdim.py "${pacmap[@]}"
py umap_symmetry.py --with numba==0.68.1 --with umap-learn==0.6.0
py umap_graph.py --with numba==0.68.1 --with umap-learn==0.6.0
for release in 0.6.0 0.5.12; do
    py umap_reference.py --with numba==0.68.1 --with "umap-learn==$release"
done

# The spectral-layout fixture of the crate's own UMAP tests; `-I` because it
# writes beside itself.
echo "== umap_helpers/generate_spectral_fixture.py"
uv run --no-project --python 3.12 --with scikit-learn==1.9.1 \
    --with scipy==1.18.1 --with numpy==2.5.5 --with numba==0.68.1 \
    --with umap-learn==0.6.0 python -I tests/umap_helpers/generate_spectral_fixture.py

for script in pca truncated_svd mds kmeans gmm dbscan agglomerative hdbscan; do
    echo "== $script.R"
    Rscript "$generate/$script.R"
done

julia_run() {
    echo "== julia/$2"
    julia --project="$generate/julia$1" "$generate/julia/$2"
}
julia --project="$generate/julia" -e 'using Pkg; Pkg.instantiate()'
julia --project="$generate/julia/manifold" -e 'using Pkg; Pkg.instantiate()'
for script in mds kernel_pca ppca kmeans dbscan; do
    julia_run "" "$script.jl"
done
for script in isomap spectral; do
    julia_run /manifold "manifold/$script.jl"
done
