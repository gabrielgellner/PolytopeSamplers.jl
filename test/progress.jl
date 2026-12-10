using PolytopeSamplers: PolytopeSamplers, BilliardWalk, HitAndRun, MCMCSerial, MCMCThreads, Polytope, foreach_draw,
    summarize_until_converged, warmup
using Random: Xoshiro

const triangle = Polytope([0.0, 0.0], [1.0, 1.0]; A = [1.0 1.0], b = [1.5])
const wtri = warmup(Xoshiro(1), triangle)

# A draw that takes 0.1 ms, so that a run lasts long enough to report; `sleep` waits at
# least a millisecond
function busy(x)
    t = time()
    while time() - t < 1.0e-4
    end
    return
end

function recorder()
    X = Vector{Float64}[]
    return X, x -> push!(X, copy(x))
end

# A tracker of `counts` points kept by chains that started `ago` seconds before `now`, and
# finished `ended` seconds before (0 for running chains)
function tracker(counts, ago, ended; n = 100, serial = false)
    p = PolytopeSamplers.Progress(length(counts), n, 1, serial, 1.0)
    now = time()
    for j in eachindex(counts)
        p.counts[j][] = counts[j]
        ago[j] > 0 && (p.starts[j][] = now - ago[j])
        ended[j] > 0 && (p.ends[j][] = now - ended[j])
    end
    return p, now
end

@testset "progress" begin
    @testset "reports do not change the draws" begin
        Y, f = recorder()
        foreach_draw(f, Xoshiro(2), wtri, BilliardWalk(), 1_000; thinning = 2)
        Z, g = recorder()
        @test_logs (:info, r"1 chain of 1000 points") match_mode = :any foreach_draw(g, Xoshiro(2), wtri, BilliardWalk(), 1_000; thinning = 2, progress = true)
        @test Z == Y
    end

    @testset "periodic reports of an ensemble" begin
        logs = @test_logs (:info, r"of 3 chains of 5000 points, .* left") match_mode = :any foreach_draw(
            [busy for _ in 1:3], Xoshiro(1), wtri, HitAndRun(), MCMCThreads(), 5_000; progress = 0.05,
        )
        @test_logs (:info, r"3 chains of 500 points in") match_mode = :any foreach_draw(
            [x -> nothing for _ in 1:3], Xoshiro(1), wtri, HitAndRun(), MCMCSerial(), 500; progress = true,
        )
    end

    @testset "the time left" begin
        # in parallel the slowest chain sets the end: 50 points left at 5 per second
        p, now = tracker([50, 80], [10, 10], [0, 0])
        @test_logs (:info, r"65.0% of 2 chains .* about 10 s left") PolytopeSamplers.log_progress(p, now)
        # one after another: 75 + 100 points left at the 5 per second of the running chain
        p, now = tracker([100, 25, 0], [20, 5, 0], [10, 0, 0]; serial = true)
        @test_logs (:info, r"about 35 s left") PolytopeSamplers.log_progress(p, now)
        @test PolytopeSamplers.format_seconds(90) == "90 s"
        @test PolytopeSamplers.format_seconds(600) == "10 min"
        @test PolytopeSamplers.format_seconds(5 * 3600) == "5.0 h"
        @test PolytopeSamplers.format_seconds(3 * 86400) == "3.0 days"
        @test PolytopeSamplers.format_seconds(NaN) == "unknown time"
    end

    @testset "rounds of summarize_until_converged" begin
        @test_logs (:info, r"round of 1000 points per chain") match_mode = :any summarize_until_converged(
            Xoshiro(3), wtri, BilliardWalk(); target_ess = 100, progress = true,
        )
    end

    @testset "checks" begin
        @test_throws ArgumentError foreach_draw(x -> nothing, Xoshiro(1), wtri, HitAndRun(), 10; progress = -1)
        @test_throws ArgumentError foreach_draw(x -> nothing, Xoshiro(1), wtri, HitAndRun(), 10; progress = "yes")
    end
end
