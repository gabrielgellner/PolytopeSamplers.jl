# `sparse_warmup` with the billiard walk and CRHMC on thin food webs of 30 to 200 species: the table of
# the Large food webs section of `docs/src/samplers.md`.
#
#     just bench-sparse                # S = 30, 60, 100, 200
#     just bench-sparse 30 60          # chosen sizes
#
# Up to 60 species the webs are those of `benchmark/scaling.jl`, whose growth rates are drawn
# until the polytope is nonempty, which leaves it thin. Above 60 species no draw in 1000 is
# feasible, so the growth rates move from those of a random interior point toward random
# ones and stop a fraction EPSILON short of the edge of the feasible set: EPSILON = 1.5e-4
# matched the inscribed radius of the drawn webs at 15 to 60 species, and the singular
# values of their rounding transforms. One Julia and one BLAS thread; run on a quiet machine.

using PolytopeSamplers
using PolytopeSamplers: dimension
using HiGHS: HiGHS
using JuMP: JuMP
using LinearAlgebra: BLAS
using Printf: @printf
using Random: Xoshiro

include(joinpath(@__DIR__, "..", "examples", "foodweb_study.jl"))

setting(name, default) = parse(typeof(default), get(ENV, name, string(default)))
const MAX_SECONDS = setting("BENCH_MAX_SECONDS", 600.0) # of sampling, per web
const TARGET_ESS = setting("BENCH_TARGET_ESS", 1000)
const EPSILON = 1.5e-4
const NCHAINS = 4

# The web of `benchmark/scaling.jl` up to 60 species, a thin synthetic web above
function thin_food_web(S)
    rng = Xoshiro(2026)
    web = generalized_cascade_network(rng, S, 0.15)
    x = pyramid_biomass(rng, web)
    S <= 60 && return feasible_food_web(rng, web, x).P
    coordinates = FoodWebPolytope(web, x, zeros(S)).coordinates
    index = Dict(c => k for (k, c) in enumerate(coordinates))
    θ = 5 .* rand(rng, length(coordinates))
    for (k, (kind, i, j)) in enumerate(coordinates)
        kind === :gain && (θ[k] = rand(rng) * θ[index[(:loss, j, i)]])
    end
    P0 = polytope(FoodWebPolytope(x, zeros(S), coordinates))
    r0 = -(P0.C * θ)
    r1 = growth_rates(rng, web)
    # the largest t with growth rates r0 + t (r1 - r0) for which the polytope is nonempty
    model = JuMP.Model(HiGHS.Optimizer)
    JuMP.set_silent(model)
    n = length(coordinates)
    y = JuMP.@variable(model, [1:n])
    t = JuMP.@variable(model, lower_bound = 0, upper_bound = 1.0e6)
    JuMP.@constraint(model, P0.lower .<= y .<= P0.upper)
    JuMP.@constraint(model, P0.A * y .<= P0.b)
    JuMP.@constraint(model, P0.C * y .+ t .* (r1 .- r0) .== -r0)
    JuMP.@objective(model, Max, t)
    JuMP.optimize!(model)
    r = r0 .+ (1 - EPSILON) * JuMP.value(t) .* (r1 .- r0)
    return polytope(FoodWebPolytope(x, r, coordinates))
end

function measure(S)
    P = thin_food_web(S)
    sparse_warmup(thin_food_web(15)) # compile
    tw = @elapsed w = sparse_warmup(P)
    k = dimension(w)
    # steps per effective sample to plan for: about 10 for the billiard walk, 65 to 300 for CRHMC
    for (method, guess) in ((BilliardWalk(), 15), (CRHMC(), 400))
        sample(Xoshiro(0), w, method, MCMCSerial(), 5, 2; progress = false) # compile
        # two pilots, whose difference gives the rate after CRHMC's step-size warm-up
        t1 = @elapsed sample(Xoshiro(1), w, method, MCMCSerial(), 20, NCHAINS; progress = false)
        t2 = @elapsed sample(Xoshiro(1), w, method, MCMCSerial(), 220, NCHAINS; progress = false)
        steps_per_second = 200NCHAINS / max(t2 - t1, 1.0e-3)
        # a run to about TARGET_ESS within MAX_SECONDS, with 1000 stored points per chain
        steps = clamp(round(Int, guess * TARGET_ESS / NCHAINS), 1000, max(1000, floor(Int, MAX_SECONDS * steps_per_second / NCHAINS)))
        thinning = max(1, steps ÷ 1000)
        N = steps ÷ thinning
        ts = @elapsed X = sample(Xoshiro(2), w, method, MCMCSerial(), N, NCHAINS; thinning, progress = false)
        d = diagnostics(X)
        @printf(
            "| %d | %d | %d | %.2g s | %s | %.3g | %.3g | %.0f | %.2g ms | %.2g GB |\n", S, length(P.lower), k, tw,
            nameof(typeof(method)), d.min_ess / ts, d.max_rhat, NCHAINS * N * thinning / d.min_ess,
            1000 / steps_per_second, Sys.maxrss() / 1.0e9,
        )
        flush(stdout)
    end
    return
end

function main(sizes)
    BLAS.set_num_threads(1)
    println("| S | variables | dimension k | sparse_warmup | sampler | ESS/s | R̂ | steps per ESS | time per step | peak memory |")
    println("|---|---|---|---|---|---|---|---|---|---|")
    for S in sizes
        measure(S)
        flush(stdout)
    end
    return
end

main(isempty(ARGS) ? [30, 60, 100, 200] : parse.(Int, ARGS))
