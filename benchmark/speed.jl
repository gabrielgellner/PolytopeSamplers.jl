# The speed tables of docs/src/samplers.md: effective samples per second of each sampler on
# the uniform distribution and on densities, steps per effective sample as the dimension
# grows, and a badly scaled box with and without rounding.
#
#     just bench               # all sections, about an hour
#     just bench uniform       # one or more of: uniform, targets, growth, box
#
# Run it on a quiet machine: timings of identical chains differed by a factor of 2 under
# background load. Every timed run uses one Julia thread and one BLAS thread, lasts at least
# MIN_SECONDS, and is repeated REPEATS times; the tables report the median. A run that cannot
# reach about TARGET_ESS effective samples within MAX_SECONDS reports what it reached, with
# its R̂. The growth table counts steps, so it does not depend on load.

using PolytopeSamplers
using PolytopeSamplers: dimension, nvars
using LinearAlgebra: BLAS, Diagonal, norm
using Printf: @sprintf
using Random: Xoshiro
using Statistics: median

include(joinpath(@__DIR__, "..", "examples", "foodweb_study.jl"))

# Environment variables shorten a run to check the script: BENCH_MIN_SECONDS=0.1
# BENCH_MAX_SECONDS=1 BENCH_REPEATS=1 BENCH_TARGET_ESS=100
setting(name, default) = parse(typeof(default), get(ENV, name, string(default)))
const MIN_SECONDS = setting("BENCH_MIN_SECONDS", 5.0)
const MAX_SECONDS = setting("BENCH_MAX_SECONDS", 30.0)
const REPEATS = setting("BENCH_REPEATS", 3)
const TARGET_ESS = setting("BENCH_TARGET_ESS", 1000)
const NCHAINS = 4

Threads.nthreads() == 1 || @warn "run with one Julia thread (julia -t 1) for comparable timings"
BLAS.set_num_threads(1)

# ── Polytopes ────────────────────────────────────────────────────────────────

simplex(k) = Polytope(zeros(k), fill(Inf, k); A = ones(1, k), b = [1.0])

# `m` halfspaces with random unit normals at distances 1 to 2 from the origin
function random_polytope(k, m; seed = 1)
    A = randn(Xoshiro(seed), m, k)
    A ./= norm.(eachrow(A))
    return Polytope(fill(-Inf, k), fill(Inf, k); A, b = ones(m) .+ rand(Xoshiro(seed + 1), m))
end

# A food web of `S` species from examples/foodweb_study.jl
function food_web(S)
    rng = Xoshiro(2026)
    web = generalized_cascade_network(rng, S, 0.15)
    return feasible_food_web(rng, web, pyramid_biomass(rng, web)).P
end

# ── Timing ───────────────────────────────────────────────────────────────────

# The median effective samples per second over REPEATS runs of `NCHAINS` chains, each run
# long enough for about TARGET_ESS effective samples and at least MIN_SECONDS, at most
# MAX_SECONDS; also the smallest ESS and largest R̂ of the last run
function ess_rate(model, method; pilot = 200, max_seconds = MAX_SECONDS, repeats = REPEATS)
    sample(Xoshiro(0), model, method, MCMCSerial(), 20, 2; progress = false) # compile
    t0 = @elapsed X = sample(Xoshiro(1), model, method, MCMCSerial(), pilot, NCHAINS; progress = false)
    ess0 = max(diagnostics(X).min_ess, 1.0)
    # the steps that reach TARGET_ESS, kept between MIN_SECONDS and MAX_SECONDS
    N = round(Int, pilot * TARGET_ESS / ess0)
    N = clamp(N, ceil(Int, pilot * MIN_SECONDS / t0), max(pilot, floor(Int, pilot * max_seconds / t0)))
    rates, d = Float64[], nothing
    for rep in 1:repeats
        t = @elapsed X = sample(Xoshiro(10 + rep), model, method, MCMCSerial(), N, NCHAINS; progress = false)
        d = diagnostics(X)
        push!(rates, d.min_ess / t)
    end
    return (; rate = median(rates), spread = extrema(rates), ess = d.min_ess, rhat = d.max_rhat, steps = N)
end

fmt_rate(r) = r.rate >= 10 ? replace(string(round(Int, r.rate)), r"(\d)(?=(\d{3})+$)" => s"\1 ") :
    @sprintf("%.2g", r.rate)
cell(r) = r === nothing ? "" : r.rhat < 1.01 ? fmt_rate(r) : string(fmt_rate(r), " (R̂ ", round(r.rhat; digits = 2), ")")

function print_table(title, columns, rows)
    println("\n", title, "\n")
    println("| | ", join(first.(columns), " | "), " |")
    println("|---", "|---"^length(columns), "|")
    for (name, results) in rows
        println("| ", name, " | ", join(cell.(results), " | "), " |")
    end
    return flush(stdout)
end

# Progress on stderr, so that stdout holds only the tables
progress(args...) = (println(stderr, args...); flush(stderr))

# ── Sections ─────────────────────────────────────────────────────────────────

const UNIFORM_METHODS = [
    ("Billiard", BilliardWalk()), ("CHRR", CoordinateHitAndRun()), ("HitAndRun", HitAndRun()),
    ("CRHMC", CRHMC()), ("Dikin", DikinWalk()), ("Vaidya", VaidyaWalk()), ("ACHR", ACHR()),
]

# Samplers whose runs take minutes without reaching useful effective sample sizes above
# about 120 dimensions
slow_in_high_dimensions(name) = name in ("CRHMC", "Dikin", "Vaidya", "ACHR")

function uniform_section()
    cases = [
        ("simplex, 10 dimensions", simplex(10)),
        ("simplex, 80 dimensions", simplex(80)),
        ("random, 100 dimensions, 500 constraints", random_polytope(100, 500)),
        ("random, 200 dimensions, 1000 constraints", random_polytope(200, 1000)),
        ("random, 10 dimensions, 100 constraints", random_polytope(10, 100)),
        ("random, 10 dimensions, 2000 constraints", random_polytope(10, 2000)),
        ("food web, 15 species", food_web(15)),
        ("food web, 30 species", food_web(30)),
    ]
    rows = map(cases) do (name, P)
        w = warmup(Xoshiro(1), P)
        k = dimension(w)
        results = map(UNIFORM_METHODS) do (mname, m)
            slow_in_high_dimensions(mname) && k > 120 && return nothing
            progress("uniform: $name (k = $k), $mname")
            ess_rate(w, m)
        end
        ("$name ($k)", results)
    end
    return print_table("Effective samples per second, uniform distribution (dimension in parentheses):", UNIFORM_METHODS, rows)
end

const DENSITY_METHODS = [
    ("HitAndRun", HitAndRun()), ("CHRR", CoordinateHitAndRun()), ("CRHMC", CRHMC()), ("Dikin", DikinWalk()),
]

function targets_section()
    cube = Polytope(fill(-1.0, 20), fill(1.0, 20))
    Σ = [0.5^abs(i - j) for i in 1:20, j in 1:20] ./ 4
    web = food_web(15)
    lo, hi = ranges(web)
    web_Σ = Matrix(Diagonal(((hi .- lo) ./ 5) .^ 2 .+ 1.0e-6))
    targets = [
        ("correlated Gaussian on the 20-cube", GaussianTarget(cube, zeros(20), Σ)),
        ("exponential on the 20-simplex", ExponentialTarget(simplex(20), collect(1.0:20))),
        ("least squares, 3 rows, on the 20-cube", LeastSquaresTarget(cube, randn(Xoshiro(3), 3, 20), zeros(3); sd = 0.3)),
        (
            "Dirichlet(2) on the 10-simplex",
            Target(Polytope(zeros(10), ones(10); C = ones(1, 10), d = [1.0]), x -> sum(log, x); gradient = (g, x) -> (g .= 1 ./ x)),
        ),
        ("Gaussian on the 15-species food web", GaussianTarget(web, (lo .+ hi) ./ 2, web_Σ)),
    ]
    rows = map(targets) do (name, t)
        results = map(DENSITY_METHODS) do (mname, m)
            progress("targets: $name, $mname")
            ess_rate(t, m)
        end
        (name, results)
    end
    return print_table("Effective samples per second, densities:", DENSITY_METHODS, rows)
end

# Steps per effective sample on simplices of growing dimension, from one run each to about
# TARGET_ESS effective samples, of at most 4 MAX_SECONDS; for CoordinateHitAndRun, coordinate
# moves. The count does not depend on load. Chains that have not converged understate it, as
# their ESS is not reliable, so such entries show R̂ and leave the growth out.
function growth_section()
    methods = [
        ("Billiard", BilliardWalk(), 1), ("CRHMC", CRHMC(), 1), ("CHRR", CoordinateHitAndRun(), :k),
        ("Dikin", DikinWalk(), 1), ("HitAndRun", HitAndRun(), 1),
    ]
    dims = (10, 20, 40, 80)
    costs = Dict{String, Vector{Float64}}()
    rhats = Dict{String, Vector{Float64}}()
    for k in dims
        w = warmup(Xoshiro(1), simplex(k))
        for (name, m, per) in methods
            progress("growth: k = $k, $name")
            r = ess_rate(w, m; max_seconds = 4 * MAX_SECONDS, repeats = 1)
            moves = NCHAINS * r.steps * (per === :k ? k : 1)
            push!(get!(costs, name, Float64[]), moves / r.ess)
            push!(get!(rhats, name, Float64[]), r.rhat)
        end
    end
    println("\nSteps per effective sample on simplices of ", first(dims), " to ", last(dims), " dimensions:\n")
    println("| Sampler | ", join(dims, " | "), " | growth |")
    println("|---", "|---"^(length(dims) + 1), "|")
    x = log.(collect(dims))
    for (name, _, _) in methods
        y = log.(costs[name])
        slope = sum((x .- sum(x) / length(x)) .* (y .- sum(y) / length(y))) / sum(abs2, x .- sum(x) / length(x))
        cells = [rh < 1.01 ? string(round(c; sigdigits = 3)) : string(round(c; sigdigits = 3), " (R̂ ", round(rh; digits = 2), ")") for (c, rh) in zip(costs[name], rhats[name])]
        growth = all(<(1.01), rhats[name]) ? string("k^", round(slope; digits = 2)) : "not converged"
        println("| ", name, " | ", join(cells, " | "), " | ", growth, " |")
    end
    return flush(stdout)
end

function box_section()
    sides = 10.0 .^ range(-3, 3; length = 20)
    P = Polytope(zeros(20), sides)
    methods = [("Billiard", BilliardWalk()), ("Dikin", DikinWalk())]
    rows = map((:none, :ellipsoid)) do rounding
        w = warmup(Xoshiro(1), P; rounding)
        results = map(methods) do (mname, m)
            progress("box: rounding = $rounding, $mname")
            ess_rate(w, m)
        end
        ("`rounding = :$rounding`", results)
    end
    return print_table("Effective samples per second, box with sides 1e-3 to 1e3:", methods, rows)
end

# ── Main ─────────────────────────────────────────────────────────────────────

const SECTIONS = Dict(
    "uniform" => uniform_section, "targets" => targets_section, "growth" => growth_section,
    "box" => box_section,
)

function main(args)
    names = isempty(args) ? ["uniform", "targets", "growth", "box"] : args
    unknown = setdiff(names, keys(SECTIONS))
    isempty(unknown) || error("unknown sections $(unknown); choose from $(sort(collect(keys(SECTIONS))))")
    progress("PolytopeSamplers ", pkgversion(PolytopeSamplers), ", Julia ", VERSION, ", ", Sys.cpu_info()[1].model)
    Sys.isunix() && progress("load average at start: ", round.(Sys.loadavg(); digits = 2))
    for name in names
        SECTIONS[name]()
    end
    Sys.isunix() && progress("load average at end: ", round.(Sys.loadavg(); digits = 2))
    return
end

main(ARGS)
