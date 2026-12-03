# Shared JSON writer for the Julia fixture generators.
#
# The committed Julia fixtures were produced with Julia 1.13.4; each fixture's
# "packages" field records that and the package versions, which the two
# Project.toml files pin exactly. The committed Manifest.toml files pin every
# indirect dependency as well. To install them, from the repository root:
#     julia --project=tests/fixtures/generate/julia -e 'using Pkg; Pkg.instantiate()'
#     julia --project=tests/fixtures/generate/julia/manifold -e 'using Pkg; Pkg.instantiate()'
using Dates, JSON, Pkg

const FIXTURES = normpath(joinpath(@__DIR__, ".."), "..")

function packageversion(name)
    for info in values(Pkg.dependencies())
        info.name == name && return string(info.version)
    end
    error("package $name is not in the active project")
end

"Write one fixture; keep the old date when nothing else changed."
function write_fixture(relative, generator, packages, payload)
    path = joinpath(FIXTURES, relative)
    fields = Pair{String,Any}[
        "generator" => "tests/fixtures/generate/julia/$generator",
        "packages" => merge(Dict("julia" => string(VERSION)),
                            Dict(p => packageversion(p) for p in packages)),
        "generated" => string(today()),
        payload...]
    render(f) = "{\n" * join([" $(JSON.json(k)): $(JSON.json(v))" for (k, v) in f], ",\n") * "\n}\n"
    if isfile(path)
        old = JSON.parsefile(path)
        previous = fields[3]
        fields[3] = "generated" => old["generated"]
        render(fields) == read(path, String) || (fields[3] = previous)
    end
    write(path, render(fields))
    println(relative, " ", filesize(path))
end

readinput(relative) = JSON.parsefile(joinpath(FIXTURES, relative))
matrix(rows) = Float64[rows[i][j] for i in eachindex(rows), j in eachindex(rows[1])]
rows(m) = [m[i, :] for i in axes(m, 1)]
