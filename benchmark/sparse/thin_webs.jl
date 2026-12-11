# Thin food webs at any size: growth rates r(t) = (1 - t) r₀ + t r₁ from those of a random
# interior point (r₀) toward random growth rates (r₁), at t = (1 - ε) t*, where t* is the
# largest t with a nonempty polytope (one linear program). Random growth rates that are
# feasible lie near the edge of the feasible set, so small ε mimics the study's webs.
include(joinpath(@__DIR__, "sparse_billiard.jl"))

function thin_food_web(S, ε; seed = 2026)
    rng = Xoshiro(seed)
    web = generalized_cascade_network(rng, S, 0.15)
    x = pyramid_biomass(rng, web)
    coordinates = FoodWebPolytope(web, x, zeros(S)).coordinates
    index = Dict(c => k for (k, c) in enumerate(coordinates))
    θ = 5 .* rand(rng, length(coordinates))
    for (k, (kind, i, j)) in enumerate(coordinates)
        kind === :gain && (θ[k] = rand(rng) * θ[index[(:loss, j, i)]])
    end
    P0 = polytope(FoodWebPolytope(x, zeros(S), coordinates))
    r0 = -(P0.C * θ)
    r1 = growth_rates(rng, web)
    # max t: C θ = -(r0 + t (r1 - r0)), θ in the box, A θ ≤ 0
    model = JuMP.Model(HiGHS.Optimizer); JuMP.set_silent(model)
    n = length(coordinates)
    th = JuMP.@variable(model, [1:n])
    JuMP.@variable(model, 0 <= t <= 1.0e6)
    JuMP.@constraint(model, P0.lower .<= th .<= P0.upper)
    JuMP.@constraint(model, P0.A * th .<= P0.b)
    JuMP.@constraint(model, P0.C * th .+ t .* (r1 .- r0) .== -r0)
    JuMP.@objective(model, Max, t)
    JuMP.optimize!(model)
    tstar = JuMP.value(t)
    r = r0 .+ (1 - ε) * tstar .* (r1 .- r0)
    return polytope(FoodWebPolytope(x, r, coordinates)), tstar
end

radius(P) = center(SparseBody(P))[2]

if abspath(PROGRAM_FILE) == abspath(joinpath(@__DIR__, "thin_webs.jl"))
    for S in (15, 30, 60)
        println("S = $S study web: r = ", round(radius(food_web(S)); sigdigits = 3))
    end
    for S in (15, 30, 60, 100, 200), ε in (0.1, 0.01, 0.001)
        P, tstar = thin_food_web(S, ε)
        println("S = $S, ε = $ε: t* = ", round(tstar; sigdigits = 3), ", r = ", round(radius(P); sigdigits = 3))
    end
end
