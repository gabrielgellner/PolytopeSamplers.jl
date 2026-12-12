using PolytopeSamplers: SparseWarmup, dimension
using Random: Xoshiro
using LinearAlgebra: Diagonal, I, norm
using AllocCheck: check_allocs
using JET: @test_opt
using JuMP: JuMP

include(joinpath(@__DIR__, "..", "examples", "foodweb_study.jl"))

const square = Polytope([0.0, 0.0], [1.0, 1.0])
const triangle = Polytope([0.0, 0.0], [1.0, 1.0]; A = [1.0 1.0], b = [1.0])
# The 3-simplex in four variables, uniform: Dirichlet(1, 1, 1, 1), with variance 3/80
const simplex4 = Polytope(zeros(4), ones(4); C = ones(1, 4), d = [1.0])
# x₂ fixed at 1/2 by its bounds, x₁ + x₃ = 1 given twice, so x₁ is uniform on [0, 1]
const fixed_line = Polytope([0.0, 0.5, 0.0], [1.0, 0.5, 1.0]; C = [1.0 1.0 1.0; 2.0 2.0 2.0], d = [1.5, 3.0])

function small_food_web()
    rng = Xoshiro(2026)
    web = generalized_cascade_network(rng, 15, 0.15)
    return feasible_food_web(rng, web, pyramid_biomass(rng, web)).P
end

# A food web of `S` species whose growth rates sit on the edge of the feasible set: those of
# a random interior point moved toward random ones as far as the polytope stays nonempty, as
# `benchmark/sparse.jl` builds its webs above 60 species
function edge_food_web(S)
    rng = Xoshiro(2026)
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
    model = JuMP.Model(PolytopeSamplers.HiGHS.Optimizer)
    JuMP.set_silent(model)
    y = JuMP.@variable(model, [1:length(coordinates)])
    t = JuMP.@variable(model, lower_bound = 0, upper_bound = 1.0e6)
    JuMP.@constraint(model, P0.lower .<= y .<= P0.upper)
    JuMP.@constraint(model, P0.A * y .<= P0.b)
    JuMP.@constraint(model, P0.C * y .+ t .* (r1 .- r0) .== -r0)
    JuMP.@objective(model, Max, t)
    JuMP.optimize!(model)
    return polytope(FoodWebPolytope(x, r0 .+ JuMP.value(t) .* (r1 .- r0), coordinates))
end

@testset "sparse_warmup" begin
    @testset "geometry" begin
        w = sparse_warmup(square)
        @test w isa SparseWarmup
        @test dimension(w) == 2
        @test w.center ≈ [0.5, 0.5] atol = 1.0e-6
        @test w.radius >= 1 - 1.0e-9
        @test occursin("2-dimensional slice", sprint(show, w))
        @test dimension(sparse_warmup(simplex4)) == 3
        wf = sparse_warmup(fixed_line)
        @test dimension(wf) == 1
        @test wf.fixed == [2]
        # The ball of `radius` around the center lies in the polytope (the Dikin ellipsoid)
        for P in (triangle, simplex4, small_food_web())
            w = sparse_warmup(P)
            @test isfeasible(P, w.center)
            rng = Xoshiro(1)
            for _ in 1:100
                y = randn(rng, size(w.G, 2))
                PolytopeSamplers.project!(w, y, zeros(size(w.E, 1)))
                y .*= w.radius / norm(y)
                @test isfeasible(P, w.center .+ w.R * y; atol = 1.0e-9)
            end
        end
    end

    @testset "uniform moments ($name, seed $seed)" for (name, P, μ, σ) in (
                ("square", square, [0.5, 0.5], fill(sqrt(1 / 12), 2)),
                ("triangle", triangle, fill(1 / 3, 2), fill(sqrt(1 / 18), 2)),
                ("simplex", simplex4, fill(0.25, 4), fill(sqrt(3 / 80), 4)),
            ), seed in 1:3
        X = sample(Xoshiro(seed), sparse_warmup(P), BilliardWalk(), MCMCSerial(), 2_000, 4; progress = false)
        @test moments_match(diagnostics(X), μ, σ)
        @test all(x -> isfeasible(P, x; atol = 1.0e-9), eachcol(reduce(hcat, X)))
    end

    @testset "fixed variables and dependent equalities" begin
        X = sample(Xoshiro(1), sparse_warmup(fixed_line), BilliardWalk(), MCMCSerial(), 2_000, 4; progress = false)
        Y = reduce(hcat, X)
        @test all(==(0.5), Y[2, :])
        @test all(x -> abs(x[1] + x[3] - 1) < 1.0e-9, eachcol(Y))
        d = diagnostics([X[j][[1], :] for j in eachindex(X)])
        @test moments_match(d, [0.5], [sqrt(1 / 12)])
    end

    # Inequalities that hold with equality over the polytope (#118, #239): x₁ + x₂ = 1 as two
    # inequalities, x₃ pinned at 0 by an inequality, and x₃ fixed by an explicit equality,
    # which leaves x₃ in no row of the barrier Hessian
    @testset "implicit equalities ($name, $method, seed $seed)" for (name, P, μ, σ) in (
                ("segment", Polytope([0.0, 0.0], [1.0, 1.0]; A = [1.0 1.0; -1.0 -1.0], b = [1.0, -1.0]), [0.5, 0.5], fill(sqrt(1 / 12), 2)),
                ("pinned", Polytope(zeros(3), ones(3); A = [1.0 1.0 0.0; 0.0 0.0 1.0], b = [1.0, 0.0]), [1 / 3, 1 / 3, 0.0], [sqrt(1 / 18), sqrt(1 / 18), 0.0]),
                ("fixed by an equality", Polytope(zeros(3), ones(3); A = [1.0 1.0 0.0], b = [1.0], C = [0.0 0.0 1.0], d = [0.3]), [1 / 3, 1 / 3, 0.3], [sqrt(1 / 18), sqrt(1 / 18), 0.0]),
                # x₁ = x₂ = x₃ by a cycle of inequalities, substituted twice (#239)
                ("chain", Polytope(zeros(3), ones(3); A = [1.0 -1.0 0.0; 0.0 1.0 -1.0; -1.0 0.0 1.0], b = zeros(3)), fill(0.5, 3), fill(sqrt(1 / 12), 3)),
                # x₁ = 2 x₂ with x₂ ≤ 1/2 from x₁ ≤ 1
                ("scaled pair", Polytope(zeros(2), ones(2); A = [1.0 -2.0; -1.0 2.0], b = zeros(2)), [0.5, 0.25], [sqrt(1 / 12), sqrt(1 / 48)]),
            ), method in (BilliardWalk(), CRHMC()), seed in 1:2
        w = sparse_warmup(P)
        @test dimension(w) == (name in ("segment", "chain", "scaled pair") ? 1 : 2)
        X = sample(Xoshiro(seed), w, method, MCMCSerial(), 2_000, 4; progress = false)
        Y = reduce(hcat, X)
        @test all(x -> isfeasible(P, x; atol = 1.0e-9), eachcol(Y))
        varying = findall(>(0), σ)
        @test all(i -> maximum(abs, Y[i, :] .- μ[i]) < 1.0e-9, setdiff(eachindex(σ), varying))
        @test moments_match(diagnostics([x[varying, :] for x in X]), μ[varying], σ[varying])
    end

    # Growth rates on the edge of the feasible set leave inequalities that hold with
    # equality, and variables fixed at a bound; the 20-species web needs two programs
    @testset "food web on the edge of its feasible set (#118)" begin
        for S in (15, 20)
            P = edge_food_web(S)
            w, wd = sparse_warmup(P), warmup(P)
            @test dimension(w) == dimension(wd)
            # The variables that `warmup` fixes are fixed here, or held by the equalities to
            # rounding error: their projection onto the slice can stay above ROW_TOL
            fixed = PolytopeSamplers.fixed_coordinates(wd)
            @test w.fixed ⊆ fixed
            X = sample(Xoshiro(1), w, BilliardWalk(), 500; progress = false)
            @test all(j -> -(reverse(extrema(view(X, j, :)))...) < 1.0e-9, fixed)
            @test all(x -> isfeasible(P, x; atol = 1.0e-9), eachcol(X))
        end
    end

    # The means of the 15-species food web agree with those of the billiard walk on `warmup`
    @testset "food web" begin
        P = small_food_web()
        rs = sample_until_converged(Xoshiro(4), sparse_warmup(P); target_ess = 2_000)
        rd = sample_until_converged(Xoshiro(5), warmup(Xoshiro(1), P); target_ess = 2_000)
        @test rs.converged && rd.converged
        a, b = rs.diagnostics, rd.diagnostics
        z = (a.mean .- b.mean) ./ sqrt.(a.mcse_mean .^ 2 .+ b.mcse_mean .^ 2)
        @test maximum(abs, z) < 5
    end

    @testset "slacks and equalities after steps" begin
        w = sparse_warmup(small_food_web())
        c = PolytopeSamplers.chain_state(BilliardWalk(), w)
        rng = Xoshiro(2)
        for _ in 1:200
            PolytopeSamplers.step!(rng, c)
            @test c.slack ≈ w.h .- w.G * c.z atol = 1.0e-9
            @test norm(w.E * c.z, Inf) < 1.0e-9
            @test isfeasible(w.polytope, c.x; atol = 1.0e-9)
        end
        @test !any(PolytopeSamplers.step!(rng, c).last_abandoned for _ in 1:10)
    end

    @testset "initial_params" begin
        w = sparse_warmup(triangle)
        X = sample(Xoshiro(1), w, BilliardWalk(), 10; initial_params = [0.1, 0.2], progress = false)
        @test size(X) == (2, 10)
        @test_throws ArgumentError sample(Xoshiro(1), w, BilliardWalk(), 10; initial_params = [0.9, 0.9], progress = false)
        c = PolytopeSamplers.start_state(BilliardWalk(), w, [0.1, 0.2])
        @test c.x ≈ [0.1, 0.2]
    end

    @testset "errors" begin
        @test_throws ArgumentError sparse_warmup(Polytope([0.0, 0.0], [1.0, Inf]))
        @test_throws ArgumentError sparse_warmup(Polytope([0.0, 0.0], [1.0, 1.0]; A = [1.0 1.0], b = [-1.0]))
        # 1e-9 wide in x₂, below the solver's accuracy, so its bounds count as equalities
        @test dimension(sparse_warmup(Polytope([0.0, 0.0], [1.0, 1.0e-9]))) == 1
        @test_throws ArgumentError sparse_warmup(Polytope(zeros(1001), ones(1001); A = ones(1, 1001), b = [1.0]))
        w = sparse_warmup(triangle)
        @test_throws ArgumentError sample(Xoshiro(1), w, HitAndRun(), 10; progress = false)
    end

    @testset "sample_until_converged and checkpoints" begin
        w = sparse_warmup(triangle)
        r = sample_until_converged(Xoshiro(1), w; target_ess = 500)
        @test r.converged
        @test isempty(r.fixed)
        c = PolytopeSamplers.start_state(BilliardWalk(), w, Xoshiro(2))
        path = tempname()
        save_checkpoint(path, c, Xoshiro(3))
        loaded = load_checkpoint(path, w)
        @test loaded.state.z == c.z
        @test loaded.state.x == c.x
    end

    @testset "steps are type stable and allocation free" begin
        c = PolytopeSamplers.chain_state(BilliardWalk(), sparse_warmup(small_food_web()))
        rng = Xoshiro(1)
        @test_opt PolytopeSamplers.step!(rng, c)
        @test isempty(check_allocs(PolytopeSamplers.step!, (typeof(rng), typeof(c))))
    end

    @testset "CRHMC" begin
        @testset "gradients match finite differences" begin
            w = sparse_warmup(small_food_web())
            n = size(w.G, 2)
            rng = Xoshiro(3)
            fresh() = PolytopeSamplers.chain_state(CRHMC(), w)
            z = 0.05 .* randn(rng, n)
            p = randn(rng, n)
            U(z) = (c = fresh(); PolytopeSamplers.metric!(c, z); c.half_logdet)
            K(z, p) = PolytopeSamplers.hamiltonian(fresh(), z, p) - U(z)
            e(i) = (v = zeros(n); v[i] = 1; v)
            ε = 1.0e-6
            # Π p and -½ Dg[Π p, Π p] from the dense metric
            s = w.h .- w.G * z
            g = Matrix(w.G' * Diagonal(1 ./ s .^ 2) * w.G)
            for j in 1:n
                all(iszero, w.G[:, j]) && (g[j, j] = 1)
            end
            gi = inv(g)
            E = Matrix(w.E)
            Π = gi - gi * E' * inv(E * gi * E') * E * gi
            u = Π * p
            dKdz = -(w.G' * ((w.G * u) .^ 2 ./ s .^ 3))
            c = fresh()
            gU = zeros(n)
            @test PolytopeSamplers.grad_potential!(gU, c, z)
            fdU = [(U(z + ε * e(i)) - U(z - ε * e(i))) / 2ε for i in 1:n]
            fdKz = [(K(z + ε * e(i), p) - K(z - ε * e(i), p)) / 2ε for i in 1:n]
            fdKp = [(K(z, p + ε * e(i)) - K(z, p - ε * e(i))) / 2ε for i in 1:n]
            @test norm(gU - fdU) < 1.0e-5 * norm(fdU)
            @test norm(dKdz - fdKz) < 1.0e-5 * norm(fdKz)
            @test norm(u - fdKp) < 1.0e-5 * norm(fdKp)
            # The refinement of the multiplier at a midpoint converges to Π p
            c = fresh()
            PolytopeSamplers.metric!(c, zeros(n))
            c.zmid .= z
            c.pmid .= p
            for iteration in 1:20
                @test PolytopeSamplers.midpoint_velocity!(c, iteration)
            end
            @test c.w ≈ u rtol = 1.0e-8
            @test PolytopeSamplers.hamiltonian(fresh(), fill(100.0, n), p) == Inf
        end

        @testset "uniform moments ($name, seed $seed)" for (name, P, μ, σ) in (
                    ("square", square, [0.5, 0.5], fill(sqrt(1 / 12), 2)),
                    ("triangle", triangle, fill(1 / 3, 2), fill(sqrt(1 / 18), 2)),
                    ("simplex", simplex4, fill(0.25, 4), fill(sqrt(3 / 80), 4)),
                ), seed in 1:3
            X = sample(Xoshiro(seed), sparse_warmup(P), CRHMC(), MCMCSerial(), 2_000, 4; progress = false)
            @test moments_match(diagnostics(X), μ, σ)
            @test all(x -> isfeasible(P, x; atol = 1.0e-9), eachcol(reduce(hcat, X)))
        end

        @testset "fixed variables and dependent equalities" begin
            X = sample(Xoshiro(1), sparse_warmup(fixed_line), CRHMC(), MCMCSerial(), 2_000, 4; progress = false)
            Y = reduce(hcat, X)
            @test all(==(0.5), Y[2, :])
            @test all(x -> abs(x[1] + x[3] - 1) < 1.0e-9, eachcol(Y))
            d = diagnostics([X[j][[1], :] for j in eachindex(X)])
            @test moments_match(d, [0.5], [sqrt(1 / 12)])
        end

        # The means of the 15-species food web agree with those of the billiard walk
        @testset "food web" begin
            w = sparse_warmup(small_food_web())
            rc = sample_until_converged(Xoshiro(4), w, CRHMC(); target_ess = 2_000)
            rb = sample_until_converged(Xoshiro(5), w; target_ess = 2_000)
            @test rc.converged && rb.converged
            a, b = rc.diagnostics, rb.diagnostics
            z = (a.mean .- b.mean) ./ sqrt.(a.mcse_mean .^ 2 .+ b.mcse_mean .^ 2)
            @test maximum(abs, filter(!isnan, z)) < 5
        end

        @testset "equalities after steps" begin
            w = sparse_warmup(small_food_web())
            c = PolytopeSamplers.chain_state(CRHMC(), w)
            rng = Xoshiro(2)
            for _ in 1:200
                PolytopeSamplers.step!(rng, c)
                @test norm(w.E * c.z, Inf) < 1.0e-9
                @test isfeasible(w.polytope, c.x; atol = 1.0e-9)
            end
            @test c.accepted / c.proposed > 0.7
        end

        @testset "initial_params and checkpoints" begin
            w = sparse_warmup(triangle)
            c = PolytopeSamplers.start_state(CRHMC(), w, [0.1, 0.2])
            @test c.x ≈ [0.1, 0.2]
            X = sample(Xoshiro(1), w, CRHMC(), 10; initial_params = [0.1, 0.2], progress = false)
            @test size(X) == (2, 10)
            c = PolytopeSamplers.start_state(CRHMC(), w, Xoshiro(2))
            PolytopeSamplers.step!(Xoshiro(3), c)
            path = tempname()
            save_checkpoint(path, c, Xoshiro(3))
            loaded = load_checkpoint(path, w)
            @test loaded.state.z == c.z
            @test loaded.state.p == c.p
            @test loaded.state.h == c.h
        end

        @testset "steps are type stable and allocation free" begin
            c = PolytopeSamplers.chain_state(CRHMC(), sparse_warmup(small_food_web()))
            rng = Xoshiro(1)
            PolytopeSamplers.step!(rng, c)
            @test_opt PolytopeSamplers.step!(rng, c)
            @test isempty(check_allocs(PolytopeSamplers.step!, (typeof(rng), typeof(c))))
        end
    end
end
