# DBSCAN cross-check fixtures from Clustering.jl, on the inputs written by
# dbscan.py. Cosine runs are omitted.
#
# Run from the repository root:
#     julia --project=tests/fixtures/generate/julia tests/fixtures/generate/julia/dbscan.jl
using Clustering, Distances
include("_common.jl")

for name in ["blobs", "moons", "tied_grid", "shared_border", "shared_border_reversed", "duplicates"]
    input = readinput("dbscan/$name.json")
    x = matrix(input["data"])
    runs = map(input["runs"]) do run
        metric = run["metric"] == "euclidean" ? Euclidean() : Cityblock()
        result = dbscan(pairwise(metric, x, dims=1), run["eps"];
                        metric=nothing, min_neighbors=run["min_samples"])
        core = sort(reduce(vcat, [c.core_indices for c in result.clusters]; init=Int[]))
        Dict("metric" => run["metric"], "eps" => run["eps"], "min_samples" => run["min_samples"],
             "labels" => result.assignments .- 1, "core" => core .- 1)
    end
    write_fixture("dbscan/$name.jl.json", "dbscan.jl", ["Clustering", "Distances"], ["runs" => runs])
end
