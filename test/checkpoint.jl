using PolytopeSamplers: PolytopeSamplers, BilliardWalk, CoordinateHitAndRun, HitAndRun, MCMCSerial, MCMCThreads,
    Polytope, Target, foreach_draw, load_checkpoint, load_warmup, ranges, read_draws, sample, save_checkpoint,
    save_warmup, warmup, write_draws
using Arrow: Arrow
using Random: Xoshiro

const triangle = Polytope([0.0, 0.0], [1.0, 1.0]; A = [1.0 1.0], b = [1.5])
const wtri = warmup(Xoshiro(1), triangle)
const other = Polytope([0.0, 0.0], [1.0, 1.0]; A = [1.0 1.0], b = [1.4])

function recorder()
    X = Vector{Float64}[]
    return X, x -> push!(X, copy(x))
end

# A function that records each draw and throws after `n` of them, as a crash would
function crashing_recorder(n)
    X = Vector{Float64}[]
    return X, x -> (length(X) == n && error("crash"); push!(X, copy(x)))
end

@testset "checkpoints" begin
    @testset "a loaded checkpoint continues the chain ($m)" for m in ALL_METHODS
        path = joinpath(mktempdir(), "state.jls")
        rng = Xoshiro(3)
        s = foreach_draw(x -> nothing, rng, wtri, m, 50; thinning = 2)
        save_checkpoint(path, s, rng; draws = 50)
        c = load_checkpoint(path, wtri)
        @test c.draws == 50
        @test c.method == m
        Y1, f1 = recorder()
        foreach_draw(f1, rng, wtri, m, 20; initial_state = s)
        Y2, f2 = recorder()
        foreach_draw(f2, c.rng, wtri, m, 20; initial_state = c.state)
        @test Y2 == Y1
    end

    @testset "an interrupted run resumed is the uninterrupted run ($m)" for m in (HitAndRun(), BilliardWalk(), CoordinateHitAndRun())
        dir = mktempdir()
        Y, f = recorder()
        foreach_draw(f, Xoshiro(4), wtri, m, 100; thinning = 3, discard_initial = 5)
        Z, g = crashing_recorder(47)
        @test_throws ErrorException foreach_draw(g, Xoshiro(4), wtri, m, 100; thinning = 3, discard_initial = 5, checkpoint = dir, checkpoint_every = 10)
        @test load_checkpoint(joinpath(dir, "chain1.jls"), wtri).draws == 40
        R, h = recorder()
        foreach_draw(h, Xoshiro(99), wtri, m, 100; thinning = 3, discard_initial = 5, resume = dir, checkpoint = dir, checkpoint_every = 10)
        @test [Z[1:40]; R] == Y
        # the end of the run is checkpointed too, so the run can be extended
        @test load_checkpoint(joinpath(dir, "chain1.jls"), wtri).draws == 100
    end

    @testset "the chains of an ensemble resume ($ensemble)" for ensemble in (MCMCThreads(), MCMCSerial())
        dir = mktempdir()
        full = [recorder() for _ in 1:3]
        foreach_draw(last.(full), Xoshiro(5), wtri, BilliardWalk(), ensemble, 60)
        crashed = [crashing_recorder(j == 2 ? 25 : 60) for j in 1:3]
        @test_throws Exception foreach_draw(last.(crashed), Xoshiro(5), wtri, BilliardWalk(), ensemble, 60; checkpoint = dir, checkpoint_every = 20)
        rest = [recorder() for _ in 1:3]
        # the same `rng`, which seeds chains that stopped before their first checkpoint
        foreach_draw(last.(rest), Xoshiro(5), wtri, BilliardWalk(), ensemble, 60; resume = dir)
        @test length(rest[1][1]) == 0 # chain 1 had finished
        @test [crashed[2][1][1:20]; rest[2][1]] == full[2][1]
        @test [crashed[3][1]; rest[3][1]] == full[3][1]
    end

    @testset "a written run resumed reads as the uninterrupted run" begin
        dir = mktempdir()
        failing = Ref(false)
        evaluations = Ref(0)
        t = Target(triangle, x -> failing[] && (evaluations[] += 1) > 400 ? error("crash") : 0.0)
        write_draws(joinpath(dir, "full.arrow"), Xoshiro(6), t, HitAndRun(), MCMCSerial(), 300, 2; block = 7)
        failing[] = true
        @test_throws Exception write_draws(
            joinpath(dir, "part1.arrow"), Xoshiro(6), t, HitAndRun(), MCMCSerial(), 300, 2;
            block = 7, checkpoint = joinpath(dir, "checkpoints"), checkpoint_every = 50,
        )
        failing[] = false
        write_draws(
            joinpath(dir, "part2.arrow"), Xoshiro(6), t, HitAndRun(), MCMCSerial(), 300, 2;
            block = 7, resume = joinpath(dir, "checkpoints"),
        )
        full = read_draws(joinpath(dir, "full.arrow"))
        parts = read_draws(joinpath.(dir, ["part1.arrow", "part2.arrow"]))
        @test parts.chains == full.chains
        @test parts.iterations == full.iterations
    end

    @testset "checks" begin
        dir = mktempdir()
        s = foreach_draw(x -> nothing, Xoshiro(1), wtri, HitAndRun(), 10; checkpoint = dir)
        @test_throws ArgumentError load_checkpoint(joinpath(dir, "chain1.jls"), warmup(Xoshiro(1), other))
        @test_throws ArgumentError foreach_draw(x -> nothing, Xoshiro(1), wtri, BilliardWalk(), 20; resume = dir)
        @test_throws ArgumentError foreach_draw(x -> nothing, Xoshiro(1), wtri, HitAndRun(), 20; resume = dir, initial_state = s)
        @test_throws ArgumentError foreach_draw(x -> nothing, Xoshiro(1), wtri, HitAndRun(), 20; checkpoint = dir, checkpoint_every = 0)
        save_warmup(joinpath(dir, "w.jls"), wtri)
        @test_throws ArgumentError load_checkpoint(joinpath(dir, "w.jls"), wtri)
        @test_throws ArgumentError load_warmup(joinpath(dir, "chain1.jls"))
        @test_throws ArgumentError foreach_draw(x -> nothing, Xoshiro(1), wtri, HitAndRun(), 20; resume = mktempdir())
        @test_throws ArgumentError foreach_draw([x -> nothing], Xoshiro(1), wtri, HitAndRun(), MCMCSerial(), 20; resume = mktempdir())
    end
end

@testset "saved warmups" begin
    dir = mktempdir()
    w = warmup(Xoshiro(2), triangle)
    ranges(w) # computes the extreme points into the cache
    save_warmup(joinpath(dir, "w.jls"), w)
    w2 = load_warmup(joinpath(dir, "w.jls"); polytope = triangle)
    @test w2.transform == w.transform
    @test w2.cache.points == w.cache.points
    @test PolytopeSamplers.constraint_hash(w2) == PolytopeSamplers.constraint_hash(w)
    for m in ALL_METHODS
        @test sample(Xoshiro(3), w2, m, 30) == sample(Xoshiro(3), w, m, 30)
    end
    @test ranges(w2) == ranges(w)
    @test_throws ArgumentError load_warmup(joinpath(dir, "w.jls"); polytope = other)
end
