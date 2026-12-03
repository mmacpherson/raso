# KMeans cross-check fixtures from Clustering.jl (best of 200 seeded starts), on
# the inputs written by kmeans.py.
#     julia --project=tests/fixtures/generate/julia tests/fixtures/generate/julia/kmeans.jl
using Clustering, Random
include("_common.jl")

for name in ["separated", "five_dimensional", "overlapping", "single_cluster", "one_per_point", "duplicates"]
    input = readinput("kmeans/$name.json")
    x = Matrix(permutedims(matrix(input["data"])))
    Random.seed!(1)
    results = [kmeans(x, input["n_clusters"]; maxiter=1000, tol=0) for _ in 1:200]
    best = argmin(r -> r.totalcost, results)
    write_fixture("kmeans/$name.jl.json", "kmeans.jl", ["Clustering"],
        ["labels" => assignments(best) .- 1, "centers" => rows(permutedims(best.centers)),
         "inertia" => best.totalcost])
end
