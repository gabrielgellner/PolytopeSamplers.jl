using Documenter
using PolytopeSamplers

DocMeta.setdocmeta!(
    PolytopeSamplers, :DocTestSetup, :(using PolytopeSamplers, Random); recursive = true,
)

makedocs(;
    modules = [PolytopeSamplers],
    sitename = "PolytopeSamplers.jl",
    authors = "Gabriel Gellner",
    format = Documenter.HTML(;
        prettyurls = get(ENV, "CI", nothing) == "true",
        canonical = "https://gabrielgellner.github.io/PolytopeSamplers.jl",
        edit_link = "main",
    ),
    pages = [
        "Home" => "index.md",
        "Guide" => [
            "Defining polytopes and warmup" => "polytopes.md",
            "Sampling and convergence" => "sampling.md",
            "Choosing a sampler" => "samplers.md",
            "Non-uniform targets" => "targets.md",
            "Parallel sampling" => "parallel.md",
            "Volume" => [
                "Estimating volume" => "volume.md",
                "Overlap and added constraints" => "overlap.md",
            ],
        ],
        "Example: constrained food webs" => "foodwebs.md",
        "Coming from limSolve" => "limsolve.md",
        "Background" => [
            "How the samplers are tested" => "testing.md",
            "Credits and references" => "credits.md",
        ],
        "API reference" => [
            "Polytopes and warmup" => "api/polytopes.md",
            "Linear inverse models" => "api/lim.md",
            "Targets" => "api/targets.md",
            "Samplers" => "api/samplers.md",
            "Sampling and diagnostics" => "api/sampling.md",
            "Streaming, files and checkpoints" => "api/long_runs.md",
            "Volume and overlap" => "api/volume.md",
        ],
    ],
    checkdocs = :exports,
)

# Deploys only on GitHub Actions; a local build stops here
deploydocs(; repo = "github.com/gabrielgellner/PolytopeSamplers.jl", devbranch = "main")
