using JuMP: JuMP
using PolytopeSamplers: PolytopeSamplers, Polytope, isfeasible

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
