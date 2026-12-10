using PolytopeSamplers: PolytopeSamplers, BilliardWalk, CoordinateHitAndRun, GaussianTarget, HitAndRun,
    MCMCDistributed, MCMCSerial, MCMCThreads, Polytope, diagnostics, foreach_draw, sample, warmup
using AllocCheck: check_allocs
using Random: Xoshiro

const triangle = Polytope([0.0, 0.0], [1.0, 1.0]; A = [1.0 1.0], b = [1.5])
const wtri = warmup(Xoshiro(1), triangle)

# A function that copies each draw into a vector, and the vector
function recorder()
    X = Vector{Float64}[]
    return X, x -> push!(X, copy(x))
end

matrix(X) = reduce(hcat, X)

# The sum of the draws, allocation free
struct Summer
    total::Vector{Float64}
end
# a loop, as AllocCheck flags the copy a broadcast makes when its arguments alias
function (s::Summer)(x)
    for i in eachindex(x)
        s.total[i] += x[i]
    end
    return
end

@testset "streaming draws" begin
    @testset "the points of sample ($m)" for m in ALL_METHODS
        for (discard_initial, thinning) in ((0, 1), (5, 3))
            X = sample(Xoshiro(7), wtri, m, 50; discard_initial, thinning)
            Y, f = recorder()
            s = foreach_draw(f, Xoshiro(7), wtri, m, 50; discard_initial, thinning)
            @test matrix(Y) == X

            # continued from the returned state
            X2 = sample(Xoshiro(8), wtri, m, 20; initial_state = s, discard_initial, thinning)
            Y2, f2 = recorder()
            foreach_draw(f2, Xoshiro(8), wtri, m, 20; initial_state = s, discard_initial, thinning)
            @test matrix(Y2) == X2

            # each chain of an ensemble
            for ensemble in (MCMCThreads(), MCMCSerial())
                Xs = sample(Xoshiro(9), wtri, m, ensemble, 30, 3; discard_initial, thinning)
                recs = [recorder() for _ in 1:3]
                states = foreach_draw(last.(recs), Xoshiro(9), wtri, m, ensemble, 30; discard_initial, thinning)
                @test [matrix(r[1]) for r in recs] == Xs
                @test length(states) == 3
            end
        end
    end

    @testset "a chain continued with discard_initial = thinning - 1 is one chain" begin
        Y, f = recorder()
        foreach_draw(f, Xoshiro(3), wtri, BilliardWalk(), 40; thinning = 4)
        Y1, f1 = recorder()
        rng = Xoshiro(3)
        s = foreach_draw(f1, rng, wtri, BilliardWalk(), 25; thinning = 4)
        foreach_draw(f1, rng, wtri, BilliardWalk(), 15; thinning = 4, discard_initial = 3, initial_state = s)
        @test Y1 == Y
    end

    @testset "the state passed is left as it was" begin
        s = foreach_draw(x -> nothing, Xoshiro(1), wtri, HitAndRun(), 10)
        x = copy(s.x)
        foreach_draw(x -> nothing, Xoshiro(2), wtri, HitAndRun(), 10; initial_state = s)
        @test s.x == x
    end

    @testset "initial_params and targets" begin
        Y, f = recorder()
        foreach_draw(f, Xoshiro(1), wtri, HitAndRun(), 5; initial_params = [0.2, 0.2])
        @test matrix(Y) == sample(Xoshiro(1), wtri, HitAndRun(), 5; initial_params = [0.2, 0.2])
        t = GaussianTarget(triangle, [0.5, 0.5], [0.1 0.0; 0.0 0.1])
        Y, f = recorder()
        foreach_draw(f, Xoshiro(1), t, CoordinateHitAndRun(), 20)
        @test matrix(Y) == sample(Xoshiro(1), t, CoordinateHitAndRun(), 20)
    end

    @testset "a long run allocates only at its start" begin
        s = Summer(zeros(2))
        foreach_draw(s, Xoshiro(1), wtri, BilliardWalk(), 10)
        short = @allocated foreach_draw(s, Xoshiro(1), wtri, BilliardWalk(), 10)
        long = @allocated foreach_draw(s, Xoshiro(1), wtri, BilliardWalk(), 100_000)
        @test long == short
        c = PolytopeSamplers.chain_state(BilliardWalk(), wtri)
        rng = Xoshiro(1)
        @test isempty(check_allocs(PolytopeSamplers.draws!, (PolytopeSamplers.OnPoint{Summer}, typeof(rng), typeof(c), Int, Int)))
    end

    @testset "the mean of a long streamed run" begin
        # summed in the order `mean` sums the stored run
        total = zeros(2)
        n = 200_000
        foreach_draw(x -> (total .+= x), Xoshiro(5), wtri, BilliardWalk(), n)
        d = diagnostics(sample(Xoshiro(5), wtri, BilliardWalk(), n))
        @test total / n ≈ d.mean
    end

    @testset "argument checks" begin
        f = x -> nothing
        @test_throws ArgumentError foreach_draw(f, Xoshiro(1), wtri, HitAndRun(), 0)
        @test_throws ArgumentError foreach_draw(f, Xoshiro(1), wtri, HitAndRun(), 5; thinning = 0)
        @test_throws ArgumentError foreach_draw(f, Xoshiro(1), wtri, HitAndRun(), 5; discard_initial = -1)
        s = foreach_draw(f, Xoshiro(1), wtri, HitAndRun(), 5)
        @test_throws ArgumentError foreach_draw(f, Xoshiro(1), wtri, HitAndRun(), 5; initial_state = s, initial_params = [0.2, 0.2])
        @test_throws ArgumentError foreach_draw([f, f], Xoshiro(1), wtri, HitAndRun(), MCMCDistributed(), 5)
        @test_throws ArgumentError foreach_draw(typeof(f)[], Xoshiro(1), wtri, HitAndRun(), MCMCThreads(), 5)
        @test_throws ArgumentError foreach_draw([f, f], Xoshiro(1), wtri, HitAndRun(), MCMCThreads(), 5; initial_params = [[0.2, 0.2]])
    end
end
