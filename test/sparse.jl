using PolytopeSamplers: SparseWarmup, dimension
using Random: Xoshiro
using LinearAlgebra: norm
using AllocCheck: check_allocs
using JET: @test_opt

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
        # x₁ + x₂ = 1 as two inequalities: an equality that only linear programs find
        @test_throws ArgumentError sparse_warmup(Polytope([0.0, 0.0], [1.0, 1.0]; A = [1.0 1.0; -1.0 -1.0], b = [1.0, -1.0]))
        @test_throws ArgumentError sparse_warmup(Polytope(zeros(1001), ones(1001); A = ones(1, 1001), b = [1.0]))
        w = sparse_warmup(triangle)
        @test_throws ArgumentError sample(Xoshiro(1), w, HitAndRun(), 10; progress = false)
        @test_throws ArgumentError sample(Xoshiro(1), w, CRHMC(), 10; progress = false)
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
end
