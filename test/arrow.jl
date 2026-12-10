using PolytopeSamplers: PolytopeSamplers, BilliardWalk, CoordinateHitAndRun, GaussianTarget, HitAndRun,
    MCMCSerial, MCMCThreads, Polytope, Target, read_draws, sample, warmup, write_draws
using Arrow: Arrow
using Random: Xoshiro

const triangle = Polytope([0.0, 0.0], [1.0, 1.0]; A = [1.0 1.0], b = [1.5])
const wtri = warmup(Xoshiro(1), triangle)

# A path in a fresh temporary directory
tmpfile() = joinpath(mktempdir(), "draws.arrow")

@testset "draws written to Arrow streams" begin
    @testset "a written run reads back as the run of sample ($m)" for m in ALL_METHODS
        path = tmpfile()
        s = write_draws(path, Xoshiro(7), wtri, m, 95; block = 10, discard_initial = 5, thinning = 3)
        r = read_draws(path)
        X = sample(Xoshiro(7), wtri, m, 95; discard_initial = 5, thinning = 3)
        @test r.chains == [X]
        @test r.iterations == [collect(6:3:(6 + 3 * 94))]
        @test r.names == ["x[1]", "x[2]"]
        @test r.stats === nothing
        @test s.x == X[:, end]
    end

    @testset "chains of an ensemble ($ensemble)" for ensemble in (MCMCThreads(), MCMCSerial())
        path = tmpfile()
        states = write_draws(path, Xoshiro(9), wtri, BilliardWalk(), ensemble, 57, 3; block = 8)
        r = read_draws(path)
        @test r.chains == sample(Xoshiro(9), wtri, BilliardWalk(), ensemble, 57, 3)
        @test length(states) == 3
        @test r.metadata["nchains"] == "3"
        @test r.metadata["method"] == "BilliardWalk()"
        @test r.metadata["PolytopeSamplers"] == string(pkgversion(PolytopeSamplers))
    end

    @testset "linear functions of the points" begin
        path = tmpfile()
        A = [1.0 1.0; 1.0 -1.0; 2.0 0.0]
        write_draws(path, Xoshiro(2), wtri, HitAndRun(), 30; transform = A, block = 7, names = ["s", "d", "2x"])
        r = read_draws(path)
        @test r.chains[1] ≈ A * sample(Xoshiro(2), wtri, HitAndRun(), 30)
        @test r.names == ["s", "d", "2x"]
        write_draws(path, Xoshiro(2), wtri, HitAndRun(), 30; transform = A[1:1, :])
        @test read_draws(path).names == ["y[1]"]
    end

    @testset "step statistics" begin
        path = tmpfile()
        t = GaussianTarget(triangle, [0.5, 0.5], [0.1 0.0; 0.0 0.1])
        write_draws(path, Xoshiro(3), t, HitAndRun(), 25; stats = true, block = 4)
        r = read_draws(path)
        @test keys(r.stats[1]) == (:lp,)
        @test length(r.stats[1].lp) == 25
        X = r.chains[1]
        μ, Σ = [0.5, 0.5], [0.1 0.0; 0.0 0.1]
        # the log density up to its constant
        lp = [-(x - μ)' * (Σ \ (x - μ)) / 2 for x in eachcol(X)]
        @test r.stats[1].lp ≈ lp .+ (r.stats[1].lp[1] - lp[1]) atol = 1.0e-12
    end

    @testset "a file cut off during the run reads to its last complete block" begin
        path = tmpfile()
        write_draws(path, Xoshiro(4), wtri, BilliardWalk(), 100; block = 10)
        X = read_draws(path).chains[1]
        bytes = read(path)
        for cut in (length(bytes) - 100, length(bytes) ÷ 2)
            write(path, bytes[1:cut])
            Y = read_draws(path).chains[1]
            @test 0 < size(Y, 2) < 100
            @test size(Y, 2) % 10 == 0
            @test Y == X[:, 1:size(Y, 2)]
        end
    end

    @testset "a run that throws keeps its points" begin
        path = tmpfile()
        evaluations = Ref(0)
        t = Target(triangle, x -> (evaluations[] += 1) > 300 ? error("stop") : 0.0)
        @test_throws ErrorException write_draws(path, Xoshiro(5), t, HitAndRun(), 1000; block = 50)
        r = read_draws(path)
        @test 0 < size(r.chains[1], 2) < 1000
        @test r.iterations[1] == 1:size(r.chains[1], 2)
    end

    @testset "argument checks" begin
        path = tmpfile()
        @test_throws ArgumentError write_draws(path, Xoshiro(1), wtri, HitAndRun(), 10; block = 0)
        @test_throws DimensionMismatch write_draws(path, Xoshiro(1), wtri, HitAndRun(), 10; names = ["a"])
        @test_throws DimensionMismatch write_draws(path, Xoshiro(1), wtri, HitAndRun(), 10; transform = ones(2, 3))
    end
end
