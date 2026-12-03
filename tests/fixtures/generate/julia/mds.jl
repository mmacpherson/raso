# Classical MDS cross-check fixtures from MultivariateStats.jl, on the inputs
# written by mds.py.
#     julia --project=tests/fixtures/generate/julia tests/fixtures/generate/julia/mds.jl
using MultivariateStats, LinearAlgebra
include("_common.jl")

for name in ["euclidean", "rank_two", "cityblock", "large_scale"]
    input = readinput("mds/$name.json")
    k = input["n_components"]
    model = fit(MDS, matrix(input["distances"]); maxoutdim=k, distances=true)
    values = eigvals(model)
    scale = maximum(values)
    embedding = Matrix(permutedims(predict(model)))
    for j in 1:k
        (j > length(values) || values[j] <= 1e-10 * scale) && (embedding[:, j] .= 0)
    end
    write_fixture("mds/$name.jl.json", "mds.jl", ["MultivariateStats"],
        ["eigenvalues" => values, "embedding" => rows(embedding)])
end
