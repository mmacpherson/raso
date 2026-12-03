# Isomap cross-check fixtures from ManifoldLearning.jl, on the inputs written by
# isomap.py. The complete-graph case is included; held-out transform is not.
#     julia --project=tests/fixtures/generate/julia/manifold tests/fixtures/generate/julia/manifold/isomap.jl
using ManifoldLearning, LinearAlgebra
include("../_common.jl")

for name in ["swiss_roll", "s_curve", "gaussian", "complete_graph"]
    input = readinput("isomap/$name.json")
    x = Matrix(permutedims(matrix(input["train"])))
    model = fit(ManifoldLearning.Isomap, x; k=input["n_neighbors"], maxoutdim=input["n_components"])
    write_fixture("isomap/$name.jl.json", "manifold/isomap.jl", ["ManifoldLearning"],
        ["eigenvalues" => ManifoldLearning.eigvals(model),
         "train_scores" => rows(permutedims(predict(model)))])
end
