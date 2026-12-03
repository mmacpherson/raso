# Kernel PCA cross-check fixtures from MultivariateStats.jl, on the inputs
# written by kernel_pca.py.
#     julia --project=tests/fixtures/generate/julia tests/fixtures/generate/julia/kernel_pca.jl
using MultivariateStats, LinearAlgebra
include("_common.jl")

for name in ["rbf", "rbf_flat", "poly2", "poly3", "cosine"]
    input = readinput("kernel_pca/$name.json")
    kernel = if input["kernel"] == "rbf"
        (x, y) -> exp(-input["gamma"] * sum(abs2, x - y))
    elseif input["kernel"] == "poly"
        (x, y) -> (input["gamma"] * dot(x, y) + input["coef0"])^input["degree"]
    else
        (x, y) -> dot(x, y) / (norm(x) * norm(y))
    end
    train = Matrix(permutedims(matrix(input["train"])))
    test = Matrix(permutedims(matrix(input["test"])))
    model = fit(KernelPCA, train; kernel=kernel, maxoutdim=input["n_components"])
    write_fixture("kernel_pca/$name.jl.json", "kernel_pca.jl", ["MultivariateStats"],
        ["eigenvalues" => eigvals(model),
         "train_scores" => rows(permutedims(predict(model))),
         "test_scores" => rows(permutedims(predict(model, test)))])
end
