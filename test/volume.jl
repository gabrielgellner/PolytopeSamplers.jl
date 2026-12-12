using PolytopeSamplers: PolytopeSamplers, Polytope, volume, warmup
using Random: Xoshiro

# The cross-polytope |x|₁ ≤ 1 in n dimensions, one inequality per sign pattern
cross_polytope(n) = Polytope(
    fill(-1.0, n), fill(1.0, n);
    A = reduce(vcat, [collect(s)' for s in Iterators.product(fill((-1.0, 1.0), n)...)]), b = ones(2^n),
)

@testset "volume" begin
    # Exact log volumes; the simplex slice x ≥ 0, Σx = 1 in n variables has (n-1)-dimensional
    # volume √n / (n-1)!
    cases = [
        ("cube", Polytope(zeros(10), ones(10)), 0.0),
        ("box", Polytope(zeros(30), collect(1.0:30.0)), sum(log, 1:30)),
        ("skinny box", Polytope(zeros(5), [1000.0, 1, 1, 1, 1]), log(1000)),
        ("simplex", Polytope(zeros(20), ones(20); A = ones(1, 20), b = [1.0]), -sum(log, 1:20)),
        ("cross-polytope", cross_polytope(8), 8 * log(2) - sum(log, 1:8)),
        ("simplex slice", Polytope(zeros(8), ones(8); C = ones(1, 8), d = [1.0]), log(8) / 2 - sum(log, 1:7)),
        ("fixed coordinate", Polytope([0.0, 0.0, 0.5], [2.0, 3.0, 0.5]), log(6)),
    ]
    # Over 50 seeds, the z-scores of the log volume had root mean square 0.9 to 1.13 and
    # stayed below 2.6
    @testset "exact volumes ($name, $cooling)" for (name, P, exact) in cases, cooling in (:balls, :gaussians)
        w = warmup(P)
        for seed in 1:3
            v = volume(Xoshiro(seed), w; cooling)
            @test v.converged
            @test v.cooling == cooling
            @test abs(v.log_volume - exact) < 4 * v.log_stderr
            @test v.log_stderr <= 0.1
            @test v.volume ≈ exp(v.log_volume)
            @test first(v.schedule) == (cooling == :balls ? Inf : maximum(v.schedule))
            @test cooling == :balls || last(v.schedule) == 0
            @test issorted(v.schedule; rev = true) && allunique(v.schedule)
            @test length(v.ratios) == length(v.schedule)
        end
    end

    @testset "automatic cooling" begin
        @test volume(Xoshiro(1), Polytope(zeros(5), ones(5))).cooling == :balls
        @test volume(Xoshiro(1), Polytope(zeros(100), ones(100)); error = 0.3).cooling == :gaussians
    end

    @testset "error" begin
        v = volume(Xoshiro(1), Polytope(zeros(5), ones(5)); error = 0.02)
        @test v.log_stderr <= 0.02
        @test abs(v.log_volume) < 4 * v.log_stderr
    end

    @testset "phases (#54)" begin
        w = warmup(Polytope(zeros(30), ones(30)))
        r_in = minimum(w.h)
        rng = Xoshiro(1)
        ρ_last = PolytopeSamplers.last_ball_radius(rng, w, r_in)
        radii, pilots = PolytopeSamplers.ball_schedule(rng, w, r_in, ρ_last, 4)
        # The pilot chains of each body before the last ball, which body_ratio continues
        @test length(pilots) == length(radii) - 1
        @test all(i -> all(c -> c.tracker.radius2 == radii[i]^2 && c.sweeps > 100, pilots[i]), eachindex(pilots))
        # A sweep counts its coordinate moves that end inside the next ball
        c = pilots[end][1]
        @test PolytopeSamplers.sweep!(c, Inf) == 30
        @test PolytopeSamplers.sweep!(c, -Inf) == 0
        @test 0 <= PolytopeSamplers.sweep!(c, radii[end]^2) <= 30
        # Batched membership tests count the same points as one at a time, drawn as columns
        # of batches of 256
        hits = PolytopeSamplers.polytope_hits(Xoshiro(2), w, (rng, z) -> PolytopeSamplers.ball_point!(rng, z, ρ_last), 600)
        rng = Xoshiro(2)
        Z = zeros(30, 256)
        @test hits == sum((256, 256, 88)) do b
            count(z -> all(w.G * PolytopeSamplers.ball_point!(rng, z, ρ_last) .<= w.h), eachcol(view(Z, :, 1:b)))
        end
    end

    @testset "Gaussian phases (#181)" begin
        w = warmup(Polytope(zeros(30), ones(30)))
        r_in = minimum(w.h)
        rng = Xoshiro(1)
        a0 = PolytopeSamplers.first_gaussian(rng, w, r_in)
        f = PolytopeSamplers.polytope_hits(rng, w, PolytopeSamplers.gaussian_point(a0), 20_000) / 20_000
        @test 0.37 < f < 0.63
        coefficients, pilots = PolytopeSamplers.gaussian_schedule(rng, w, a0, r_in, 4)
        @test first(coefficients) == a0 && issorted(coefficients; rev = true) && last(coefficients) > 0
        @test length(pilots) == length(coefficients)
        @test all(i -> all(c -> c.tracker.a == coefficients[i] && c.sweeps > 100, pilots[i]), eachindex(pilots))
        # Each Gaussian's chains continue from the last one's points, with generators of their own
        @test all(i -> all(j -> pilots[i + 1][j].sweeps > pilots[i][j].sweeps, 1:4), 1:(length(pilots) - 1))
        @test pilots[1][1].z !== pilots[2][1].z && pilots[1][1].rng !== pilots[2][1].rng
        # A sweep sums the ratio of the next Gaussian to this one over its moves; with the
        # same coefficient each ratio is 1
        c = pilots[1][1]
        @test PolytopeSamplers.sweep!(c, c.tracker.a) ≈ 30
        @test PolytopeSamplers.sweep!(c, c.tracker.a / 2) > 0
        # The next coefficient keeps the relative variance at its bound, or is 0 once the
        # uniform distribution meets it
        s = 30 .+ randn(Xoshiro(3), 1000)
        a = 1.0
        next = PolytopeSamplers.next_gaussian(a, s)
        @test 0 < next < a
        @test PolytopeSamplers.relative_variance(a - next, s) ≈ PolytopeSamplers.GAUSSIAN_VARIANCE rtol = 1.0e-6
        @test PolytopeSamplers.next_gaussian(0.01, s) == 0
        # Moves stay on the chord, and follow the truncated normal of mean -zⱼ and standard
        # deviation 1/√(2a): here on [-1, 3] around zⱼ = 0.5 with σ = 1, so z + t is a
        # standard normal on [-0.5, 3.5]
        tr = PolytopeSamplers.GaussianTracker(0.5, 1.0, 0.0, 0.0)
        z = [0.5]
        t = [PolytopeSamplers.draw(tr, Xoshiro(i), -1.0, 3.0, z, 1) for i in 1:20_000]
        @test all(x -> -1 <= x <= 3, t)
        # E[x | -0.5 ≤ x ≤ 3.5] = (φ(-0.5) - φ(3.5)) / (Φ(3.5) - Φ(-0.5)) for a standard normal x
        φ(x) = exp(-x^2 / 2) / sqrt(2π)
        @test abs(sum(t .+ 0.5) / 20_000 - (φ(-0.5) - φ(3.5)) / (0.99977 - 0.30854)) < 0.03
    end

    @testset "ball chord keeps the current point" begin
        # With |z|² rounded above ρ², the ball's chord along z₁ is the point t = -z₁, which
        # lies outside the polytope's chord [-0.3, 0.5] when z₁ = 0.4 (#43)
        tmin, tmax = PolytopeSamplers.ball_chord(-0.3, 0.5, 0.4, 1.0, 1.0 - 0.16 - 1.0e-12)
        @test tmin <= 0 <= tmax
        @test -0.3 <= tmin && tmax <= 0.5
        @test PolytopeSamplers.ball_chord(-0.3, 0.5, 0.4, 1.0, Inf) == (-0.3, 0.5)
        # Inside the ball, the chord is the intersection
        @test all(PolytopeSamplers.ball_chord(-2.0, 2.0, 0.0, 0.0, 1.0) .≈ (-1.0, 1.0))
    end

    @testset "single point and errors" begin
        v = volume(Polytope([0.2, 0.7], [0.2, 0.7]))
        @test v.volume == 1
        @test v.cooling == :balls
        @test v.log_stderr == 0
        P = Polytope(zeros(3), ones(3))
        @test volume(Xoshiro(2), P).log_volume == volume(Xoshiro(2), P).log_volume
        @test_throws ArgumentError volume(P; error = 0)
        @test_throws ArgumentError volume(P; nchains = 1)
        @test_throws ArgumentError volume(P; n = 9)
        @test_throws ArgumentError volume(P; cooling = :cubes)
        @test_throws ArgumentError volume(Polytope(zeros(2), fill(Inf, 2)))
    end
end
