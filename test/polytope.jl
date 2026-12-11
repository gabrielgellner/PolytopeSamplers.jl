using JuMP: JuMP
using PolytopeSamplers: PolytopeSamplers, Polytope, isfeasible, least_distance, ranges, projection, warmup,
    sparse_warmup, GaussianTarget
using LinearAlgebra: I
using Random: Xoshiro
using SparseArrays: SparseMatrixCSC, nnz, sparse

@testset "Polytope" begin
    triangle = Polytope([0.0, 0.0], [1.0, 1.0]; A = [1.0 1.0], b = [1.0])

    @testset "argument checks" begin
        @test_throws DimensionMismatch Polytope([0.0, 0.0], [1.0])
        @test_throws ArgumentError Polytope([0.0, 2.0], [1.0, 1.0])
        @test_throws DimensionMismatch Polytope([0.0, 0.0], [1.0, 1.0]; A = [1.0 1.0 1.0], b = [1.0])
        @test_throws DimensionMismatch Polytope([0.0, 0.0], [1.0, 1.0]; A = [1.0 1.0], b = [1.0, 2.0])
        @test_throws DimensionMismatch Polytope([0.0, 0.0], [1.0, 1.0]; C = [1.0 1.0], d = Float64[])
    end

    @testset "membership" begin
        @test [0.2, 0.3] in triangle
        @test [0.0, 1.0] in triangle
        @test !([0.6, 0.6] in triangle)
        @test !([-0.1, 0.5] in triangle)
        @test isfeasible(triangle, [0.6, 0.6]; atol = 0.25)
        line = Polytope([0.0, 0.0], [1.0, 1.0]; C = [1.0 -1.0], d = [0.0])
        @test [0.4, 0.4] in line
        @test !([0.4, 0.5] in line)
        @test_throws DimensionMismatch isfeasible(triangle, [0.1])
        # Tolerances are distances in x whatever the scale of a row (#40): 100 x₁ ≤ 50 is
        # violated by 5e-9 in x₁, within the default tolerance, and 1e-9 x₁ ≤ 0.5e-9 by 0.1
        @test [0.5 + 5.0e-9, 0.0] in Polytope([0.0, 0.0], [1.0, 1.0]; A = [100.0 0.0], b = [50.0])
        @test !([0.6, 0.0] in Polytope([0.0, 0.0], [1.0, 1.0]; A = [1.0e-9 0.0], b = [0.5e-9]))
        @test [0.5, 0.5 + 5.0e-9] in Polytope([0.0, 0.0], [1.0, 1.0]; C = [0.0 1.0e3], d = [500.0])
    end

    @testset "isempty" begin
        @test !isempty(triangle)
        @test isempty(Polytope([0.0, 0.0], [1.0, 1.0]; A = [-1.0 -1.0], b = [-3.0]))
        @test isempty(Polytope([0.0, 0.0], [1.0, 1.0]; C = [1.0 1.0], d = [5.0]))
        # Unbounded but not empty
        @test !isempty(Polytope([0.0], [Inf]))
    end

    @test sprint(show, triangle) == "Polytope in 2 variables with 1 inequalities and 0 equalities"
end

@testset "linear program retries" begin
    MOI = JuMP.MOI
    # `uncertified`: an optimum without a certified primal point, here from a mock solver whose
    # statuses are set by hand
    function mock_model(termination, primal)
        model = JuMP.Model(() -> MOI.Utilities.MockOptimizer(MOI.Utilities.Model{Float64}()))
        x = JuMP.@variable(model)
        JuMP.optimize!(model)  # attaches the mock optimizer
        MOI.Utilities.set_mock_optimize!(
            JuMP.unsafe_backend(model), mock -> MOI.Utilities.mock_optimize!(mock, termination, (primal, [1.0]))
        )
        JuMP.optimize!(model)
        return model
    end
    @test PolytopeSamplers.uncertified(mock_model(MOI.OPTIMAL, MOI.INFEASIBLE_POINT))
    @test PolytopeSamplers.uncertified(mock_model(MOI.OPTIMAL, MOI.UNKNOWN_RESULT_STATUS))
    @test !PolytopeSamplers.uncertified(mock_model(MOI.OPTIMAL, MOI.FEASIBLE_POINT))
    @test !PolytopeSamplers.uncertified(mock_model(MOI.INFEASIBLE, MOI.NO_SOLUTION))

    # `with_attributes!` solves with the settings of the retry and restores HiGHS's defaults
    # without losing the result, as `set_attribute` after a solve would
    model = PolytopeSamplers.lp(PolytopeSamplers.HiGHS.Optimizer)
    x = JuMP.@variable(model, [1:2], lower_bound = 0)
    JuMP.@constraint(model, x[1] + 2x[2] <= 4)
    JuMP.@objective(model, Max, x[1] + x[2])
    PolytopeSamplers.with_attributes!(
        JuMP.optimize!, model, "solver" => "simplex", "simplex_strategy" => PolytopeSamplers.PRIMAL_SIMPLEX,
        "presolve" => "off",
    )
    @test JuMP.is_solved_and_feasible(model)
    @test JuMP.value.(x) ≈ [4, 0]
    @test JuMP.get_attribute(model, "solver") == "choose"
    @test JuMP.get_attribute(model, "simplex_strategy") == 1
    @test JuMP.get_attribute(model, "presolve") == "choose"
    # `solve!` leaves a certified optimum alone and keeps the settings
    PolytopeSamplers.solve!(model)
    @test JuMP.is_solved_and_feasible(model) && JuMP.get_attribute(model, "simplex_strategy") == 1
end

@testset "least_distance (#174)" begin
    # Euclidean projection onto the simplex, in closed form (Held, Wolfe & Crowder 1974)
    function project_simplex(y)
        u = sort(y; rev = true)
        c = cumsum(u)
        ρ = findlast(j -> u[j] - (c[j] - 1) / j > 0, eachindex(u))
        return max.(y .- (c[ρ] - 1) / ρ, 0)
    end
    P = Polytope(zeros(5), fill(Inf, 5); C = ones(1, 5), d = [1.0])
    for y in ([0.9, 0.5, -0.2, 0.1, 0.3], [0.0, 0.0, 0.0, 0.0, 0.0], [3.0, -1.0, 2.0, 0.5, 0.0])
        @test least_distance(P, y) ≈ project_simplex(y) atol = 1.0e-6
    end
    # The point of smallest norm of the triangle x₁ + x₂ ≥ 1 in the unit square
    @test least_distance(Polytope(zeros(2), ones(2); A = [-1.0 -1.0], b = [-1.0])) ≈ [0.5, 0.5] atol = 1.0e-6
    # Badly scaled rows: the projection of (1e4, 1e4) onto x₁ + 1e3 x₂ ≤ 1e3, x ≥ 0
    @test least_distance(Polytope([0.0, 0.0], [1.0e4, 1.0e4]; A = [1.0 1.0e3], b = [1.0e3]), [1.0e4, 1.0e4]) ≈ [1.0e3, 0.0] atol = 1.0e-6
    @test_throws ArgumentError least_distance(Polytope([0.0], [1.0]; A = ones(1, 1), b = [-1.0]))
    @test_throws DimensionMismatch least_distance(P, zeros(2))
end

@testset "sparse matrices (#176)" begin
    A = [1.0 1.0 0.0; 0.0 1.0 1.0]
    C = [1.0 0.0 1.0]
    dense = Polytope(zeros(3), ones(3); A, b = [1.5, 1.2], C, d = [0.8])
    P = Polytope(zeros(3), ones(3); A = sparse(A), b = [1.5, 1.2], C, d = [0.8])
    @test P.A isa SparseMatrixCSC{Float64, Int} && P.C isa SparseMatrixCSC{Float64, Int}
    @test Polytope(zeros(3), ones(3); A = view(A, :, :), b = zeros(2)).A isa Matrix{Float64}
    @test_throws ArgumentError Polytope(zeros(3), ones(3); A = sparse([Inf 0.0 0.0]), b = [1.0])
    @test PolytopeSamplers.constraint_hash(P) == PolytopeSamplers.constraint_hash(dense)
    @test !isempty(P) && [0.4, 0.3, 0.4] in P && !([0.9, 0.9, 0.9] in P)
    @test ranges(P) == ranges(dense)
    @test ranges(P, [1.0 2.0 0.0]) == ranges(dense, [1.0 2.0 0.0])
    @test least_distance(P) ≈ least_distance(dense)
    @test projection(P, [1.0 0.0 0.0; 0.0 1.0 0.0]) ≈ projection(dense, [1.0 0.0 0.0; 0.0 1.0 0.0])
    @test intersect(P, P).A isa SparseMatrixCSC
    # Scaling divides the stored entries only
    @test nnz(first(PolytopeSamplers.scaled_polytope(P)).A) == nnz(P.A)
    # `warmup` works on a dense copy, so it gives the same warmup
    w, wd = warmup(Xoshiro(1), P), warmup(Xoshiro(1), dense)
    @test w.polytope.A isa Matrix{Float64}
    @test w.center == wd.center && w.transform == wd.transform && w.G == wd.G
    @test GaussianTarget(P, fill(0.5, 3), Matrix(0.1I, 3, 3)) isa PolytopeSamplers.Target
    sw, swd = sparse_warmup(P), sparse_warmup(dense)
    @test sw.G ≈ swd.G && sw.h ≈ swd.h && sw.E ≈ swd.E
end
