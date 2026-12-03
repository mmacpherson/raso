# Spectral embedding cross-check fixtures from ManifoldLearning.jl's symmetric
# normalised Laplacian, on the affinity matrices written by spectral.py. Columns
# are divided by sqrt(degree) here; that scaling is raso's documented output.
#     julia --project=tests/fixtures/generate/julia/manifold tests/fixtures/generate/julia/manifold/spectral.jl
using ManifoldLearning, LinearAlgebra
include("../_common.jl")

for name in ["knn_swiss_roll", "knn_moons", "knn_gaussian", "weighted_rbf"]
    input = readinput("spectral/$name.json")
    L, D = ManifoldLearning.Laplacian(matrix(input["affinity"]))
    ManifoldLearning.normalize!(L, D; α=1/2, norm=:sym)
    values, vectors = ManifoldLearning.decompose(L, input["n_components"])
    embedding = vectors ./ sqrt.(diag(D))
    write_fixture("spectral/$name.jl.json", "manifold/spectral.jl", ["ManifoldLearning"],
        ["eigenvalues" => values, "embedding" => rows(embedding)])
end
