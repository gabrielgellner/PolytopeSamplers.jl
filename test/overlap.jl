using PolytopeSamplers: PolytopeSamplers, Polytope, isfeasible, retained_fraction, warmup
using Random: Xoshiro

simplex_ineq(n) = Polytope(zeros(n), ones(n); A = ones(1, n), b = [1.0])

@testset "overlap" begin
    @testset "intersect" begin
        P = Polytope([0.0, 0.0], [2.0, 2.0]; A = [1.0 -1.0], b = [1.0], C = [1.0 1.0], d = [2.0])
        Q = Polytope([1.0, -1.0], [3.0, 1.5]; A = [1.0 1.0], b = [3.0])
        R = intersect(P, Q)
        @test R.lower == [1.0, 0.0] && R.upper == [2.0, 1.5]
        @test R.A == [1.0 -1.0; 1.0 1.0] && R.b == [1.0, 3.0]
        @test R.C == [1.0 1.0] && R.d == [2.0]
        @test [1.0, 1.0] in R && !([0.5, 1.5] in R)
        # Disjoint boxes give an empty polytope
        D = intersect(Polytope(zeros(2), ones(2)), Polytope([2.0, 0.0], [3.0, 1.0]))
        @test isempty(D)
        @test !isempty(intersect(Polytope(zeros(2), ones(2)), Polytope([1.0, 0.0], [3.0, 1.0])))
        @test_throws DimensionMismatch intersect(Polytope(zeros(2), ones(2)), Polytope(zeros(3), ones(3)))
    end

    # Exact log fractions. Over 50 seeds the z-scores of the log fraction had root mean square
    # 0.92 to 1.15 and stayed below 3.1 (the cube corner keeps 1/10! in 6 phases)
    cases = [
        ("square half", Polytope(zeros(2), ones(2)), (([1.0, 1.0], 1.0),), log(0.5)),
        ("cube corner", Polytope(zeros(10), ones(10)), ((ones(10), 1.0),), -sum(log, 1:10)),
        ("simplex vertex", simplex_ineq(8), (([-1.0; zeros(7)], -0.5),), 8 * log(0.5)),
        ("shifted cube", Polytope(zeros(6), ones(6)), (Polytope(fill(0.3, 6), fill(1.3, 6)),), 6 * log(0.7)),
        # the simplex slice x ≥ 0, Σx = 1 with every coordinate at most 1/2 keeps a quarter
        (
            "slice", Polytope(zeros(3), ones(3); C = ones(1, 3), d = [1.0]),
            (Polytope(zeros(3), fill(0.5, 3); C = ones(1, 3), d = [1.0]),), log(0.25),
        ),
    ]
    @testset "exact fractions ($name)" for (name, P, steps, exact) in cases
        for seed in 1:3
            r = retained_fraction(Xoshiro(seed), P, steps...)
            @test r.converged
            @test only(r.status) == :partial
            @test only(r.log_stderr) <= 0.1
            @test abs(only(r.log_fraction) - exact) < 4 * only(r.log_stderr)
            @test only(r.fraction) ≈ exp(only(r.log_fraction))
            @test only(r.phases) >= 1
        end
    end

    @testset "nested steps" begin
        # x₁ ≤ 1/2 keeps 1/2, then x₂ ≤ 1/2 and x₃ ≤ 1/4 keep 1/8, then Σx ≤ 1/2 keeps the
        # simplex of side 1/2 less its part above x₃ = 1/4, out of a box of volume 1/16
        exact = [log(1 / 2), log(1 / 8), log((0.5^4 - 0.25^4) / 24) - log(1 / 16)]
        P = Polytope(zeros(4), ones(4))
        steps = (([1.0, 0, 0, 0], 0.5), ([0 1.0 0 0; 0 0 1.0 0], [0.5, 0.25]), (ones(4), 0.5))
        for seed in 1:3
            r = retained_fraction(Xoshiro(seed), P, steps...)
            @test r.status == [:partial, :partial, :partial]
            @test all(abs.(r.log_fraction .- exact) .< 4 .* r.log_stderr)
            @test r.cumulative ≈ exp.(cumsum(r.log_fraction))
            @test r.cumulative_log_stderr ≈ sqrt.(cumsum(r.log_stderr .^ 2))
            @test abs(log(r.cumulative[end]) - sum(exact)) < 4 * r.cumulative_log_stderr[end]
            @test length(r.polytopes) == 3
            @test isfeasible(r.polytopes[3], [0.1, 0.1, 0.1, 0.1]) && !isfeasible(r.polytopes[3], [0.1, 0.1, 0.3, 0.0])
        end
    end

    @testset "redundant, empty, lower dimensional and skipped steps" begin
        cube = Polytope(zeros(3), ones(3))
        r = retained_fraction(Xoshiro(1), cube, (ones(3), 3.0), (ones(3), 1.5), (ones(3), -1.0), ([1.0, 0, 0], 0.5))
        @test r.status == [:redundant, :partial, :empty, :skipped]
        @test r.fraction[1] == 1 && r.log_stderr[1] == 0
        @test abs(r.log_fraction[2] - log(0.5)) < 4 * r.log_stderr[2]
        @test r.fraction[3] == 0 && r.cumulative[3] == 0 && r.cumulative[4] == 0
        @test isnan(r.fraction[4])
        @test r.phases == [0, r.phases[2], 0, 0]
        # P inside Q: every row of Q is redundant
        @test only(retained_fraction(cube, Polytope(fill(-1.0, 3), fill(2.0, 3))).status) == :redundant
        # Disjoint polytopes
        @test only(retained_fraction(cube, Polytope(fill(2.0, 3), fill(3.0, 3))).status) == :empty
        # Touching at a face, and an equality that cuts the cube
        r = retained_fraction(cube, ([1.0, 0, 0], 0.0))
        @test only(r.status) == :lower_dimensional && only(r.fraction) == 0
        r = retained_fraction(cube, Polytope(zeros(3), ones(3); C = [1.0 1.0 0.0], d = [1.0]))
        @test only(r.status) == :lower_dimensional
        # Caps of the thin wedge below x₁ = 0.004 are narrower than atol in x₂, so their warmups
        # drop that direction; warmup threw on the empty ball radius before #158
        wedge = Polytope([0.0, -1], [1.0, 1]; A = [-1.0e-6 1; -1.0e-6 -1], b = [0.0, 0])
        r = retained_fraction(Xoshiro(3), wedge, ([1.0, 0.0], 0.0005))
        @test only(r.status) == :lower_dimensional && only(r.fraction) == 0
        # A cap too thin for any chain point: a fraction of 1 with the rule-of-three error,
        # which was 0 before #155
        r = retained_fraction(Xoshiro(2), cube, ([1.0, 0, 0], 1 - 1.0e-6))
        @test only(r.status) == :partial && only(r.fraction) == 1
        @test 0 < only(r.log_stderr) < 0.01
        # An equality that P already satisfies is redundant
        slice = Polytope(zeros(3), ones(3); C = ones(1, 3), d = [1.0])
        @test only(retained_fraction(slice, Polytope(zeros(3), ones(3); C = fill(2.0, 1, 3), d = [2.0])).status) == :redundant
        # A redundant row does not change the polytope, and a cutting one in the same step counts
        r = retained_fraction(Xoshiro(2), cube, ([1.0 0 0; 0 1.0 0], [2.0, 0.5]))
        @test only(r.status) == :partial && abs(only(r.log_fraction) - log(0.5)) < 4 * only(r.log_stderr)
    end

    @testset "chains" begin
        w = warmup(Polytope(zeros(5), ones(5)))
        a = [1.0, 2.0, 0.0, 0.0, -1.0]
        c = PolytopeSamplers.CutChain(Xoshiro(1), w, a)
        for _ in 1:150
            PolytopeSamplers.sweep!(c)
        end
        # The tracked linear form matches a ⋅ x
        @test PolytopeSamplers.monitor(c) ≈ a' * (w.center + w.transform * c.z)
        @test PolytopeSamplers.sweep!(c, Inf) == 5
        @test PolytopeSamplers.sweep!(c, -Inf) == 0
    end

    @testset "errors" begin
        P = Polytope(zeros(2), ones(2))
        @test_throws DimensionMismatch retained_fraction(P, (ones(3), 1.0))
        @test_throws DimensionMismatch retained_fraction(P, Polytope(zeros(3), ones(3)))
        @test_throws ArgumentError retained_fraction(P, ones(2))
        @test_throws ArgumentError retained_fraction(P, ([Inf, 1.0], 1.0))
        @test_throws ArgumentError retained_fraction(P, (ones(2), 1.0); error = 0)
        @test_throws ArgumentError retained_fraction(Polytope(zeros(2), [1.0, Inf]), (ones(2), 1.0))
        @test_throws ArgumentError retained_fraction(Polytope(zeros(2), ones(2); A = ones(1, 2), b = [-1.0]), (ones(2), 1.0))
    end
end
