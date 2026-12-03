# PPCA cross-check fixtures from MultivariateStats.jl's maximum-likelihood fit,
# on the inputs written by ppca.py. It uses the divisor n - 1.
#     julia --project=tests/fixtures/generate/julia tests/fixtures/generate/julia/ppca.jl
using MultivariateStats, LinearAlgebra
include("_common.jl")

for name in ["tall", "wider", "one_factor"]
    input = readinput("ppca/$name.json")
    x = Matrix(permutedims(matrix(input["data"])))
    model = fit(PPCA, x; method=:ml, maxoutdim=input["n_components"])
    w = MultivariateStats.loadings(model)
    covariance = Matrix(Symmetric(w * w' + var(model) * I))
    write_fixture("ppca/$name.jl.json", "ppca.jl", ["MultivariateStats"],
        ["noise_variance" => var(model), "covariance" => rows(covariance)])
end
