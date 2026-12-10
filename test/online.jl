using PolytopeSamplers: PolytopeSamplers, BilliardWalk, CoordinateHitAndRun, DrawHistogram, HitAndRun, MCMCSerial,
    OnlineSummary, Polytope, diagnostics, foreach_draw, sample, summarize_until_converged, summary_variances, warmup
using Random: Xoshiro, randn
using Statistics: mean, median, std

const simplex10 = Polytope(zeros(10), fill(Inf, 10); A = ones(1, 10), b = [1.0])
const wsimplex = warmup(Xoshiro(1), simplex10)

function summaries_of(chains; kwargs...)
    ss = [OnlineSummary(size(X, 1); kwargs...) for X in chains]
    for (s, X) in zip(ss, chains), x in eachcol(X)
        s(x)
    end
    return ss
end

@testset "online summaries" begin
    @testset "the diagnostics of stored chains ($m)" for m in (BilliardWalk(), HitAndRun(), CoordinateHitAndRun())
        chains = sample(Xoshiro(2), wsimplex, m, MCMCSerial(), 20_000, 4)
        d = diagnostics(chains; kind = :basic)
        o = diagnostics(summaries_of(chains))
        @test o.mean ≈ d.mean rtol = 1.0e-12
        @test o.std ≈ d.std rtol = 1.0e-12
        # lugsail batch means against the autocorrelation sum of MCMCDiagnosticTools, both the
        # ESS of the mean; bounds checked under 50 seeds for each sampler
        r = o.ess ./ d.ess
        @test 0.8 < median(r) < 1.25
        @test all(0.4 .< r .< 2.5)
        @test o.max_rhat ≈ d.max_rhat atol = 0.01
        @test o.mcse_mean ≈ o.std ./ sqrt.(o.ess)
    end

    @testset "linear functions" begin
        chains = sample(Xoshiro(3), wsimplex, BilliardWalk(), MCMCSerial(), 2_000, 2)
        A = randn(Xoshiro(4), 3, 10)
        ss = [OnlineSummary(A) for _ in 1:2]
        for (s, X) in zip(ss, chains), x in eachcol(X)
            s(x)
        end
        @test diagnostics(ss).mean ≈ diagnostics([A * X for X in chains]).mean
        @test diagnostics(ss).std ≈ diagnostics([A * X for X in chains]).std
    end

    @testset "lugsail batch means remove the bias of short batches" begin
        # An AR(1) series with φ = 0.95 and unit innovations has asymptotic variance
        # 1 / (1 - φ)² = 400 and an autocorrelation time of 39. With 4096 points the stored
        # batches hold 64 points and their pairs 128, and plain batch means of the pairs fall
        # about 15% short; checked under 10 sets of 1000 seeds.
        φ, truth = 0.95, 400.0
        plain, lugsail = Float64[], Float64[]
        for seed in 1:1000
            rng = Xoshiro(seed)
            s = OnlineSummary(1)
            y = randn(rng) / sqrt(1 - φ^2)
            for _ in 1:4096
                s([y])
                y = φ * y + randn(rng)
            end
            push!(plain, summary_variances(s; lugsail = false)[2][1] * s.n / truth)
            push!(lugsail, summary_variances(s)[2][1] * s.n / truth)
        end
        @test mean(plain) < 0.9
        @test abs(mean(lugsail) - 1) < 0.06
    end

    @testset "batches stay between batches and twice as many" begin
        s = OnlineSummary(2; batches = 8)
        for i in 1:1_000
            s([i, -i])
            @test s.batch * s.nbatches + s.inbatch == i
            @test s.nbatches < 16
            i >= 16 && @test s.nbatches >= 8
        end
        @test s.batch == 64
        @test_throws ArgumentError OnlineSummary(2; batches = 3)
    end

    @testset "constant variables and allocation" begin
        s = OnlineSummary(2)
        for i in 1:100
            s([1.0, i])
        end
        d = diagnostics([s, s])
        @test isnan(d.ess[1]) && isnan(d.rhat[1])
        @test !isnan(d.ess[2])
        x = [0.5, 0.5]
        @test (@allocated s(x)) == 0
        A = OnlineSummary([1.0 2.0])
        A(x)
        @test (@allocated A(x)) == 0
    end
end

@testset "histograms" begin
    @testset "counts" begin
        h = DrawHistogram([1.0, 1.0], 0:0.5:2)
        for x in ([0.0, 0.1], [0.3, 0.3], [1.0, 1.0], [0.5, 0.0], [-1.0, 0.0], [2.0, 0.5])
            h(x)
        end
        @test h.counts == [1, 2, 0, 1]
        @test h.outside == 2
        h(zeros(2) .+ 1.0) # the last edge closes the last bin
        @test h.counts == [1, 2, 0, 2]
    end

    @testset "two dimensions on logarithmic bins, merged across chains" begin
        edges = exp10.(range(-4, 0; length = 17))
        hs = [DrawHistogram([1.0 zeros(1, 9); 0.0 1.0 zeros(1, 8)], edges, edges) for _ in 1:3]
        chains = sample(Xoshiro(5), wsimplex, BilliardWalk(), MCMCSerial(), 500, 3)
        for (h, X) in zip(hs, chains), x in eachcol(X)
            h(x)
        end
        H = merge(hs...)
        @test sum(H.counts) + H.outside == 1_500
        manual = zeros(Int, 16, 16)
        for X in chains, x in eachcol(X)
            i, j = searchsortedlast(edges, x[1]), searchsortedlast(edges, x[2])
            1 <= i <= 16 && 1 <= j <= 16 && (manual[i, j] += 1)
        end
        @test H.counts == manual
        x = chains[1][:, 1]
        @test (@allocated hs[1](x)) == 0
        @test_throws ArgumentError merge(hs[1], DrawHistogram([1.0 zeros(1, 9); 0.0 1.0 zeros(1, 8)], edges, edges[1:10]))
    end

    @testset "checks" begin
        @test_throws ArgumentError DrawHistogram([1.0], [1.0])
        @test_throws ArgumentError DrawHistogram([1.0], [2.0, 1.0])
        @test_throws DimensionMismatch DrawHistogram(ones(3, 2), 0:1, 0:1)
    end
end

@testset "summarize_until_converged" begin
    for seed in 1:3
        r = summarize_until_converged(Xoshiro(seed), wsimplex, BilliardWalk(); target_ess = 400)
        d = r.diagnostics
        @test r.converged
        @test d.min_ess >= 400 && d.max_rhat < 1.01
        # the uniform distribution on the simplex has mean 1 / 11 in each coordinate
        @test all(abs.(d.mean .- 1 / 11) .< 5 .* d.mcse_mean)
        @test length(r.summaries) == 8
        @test sum(s -> s.n, r.summaries) == 4 * r.n
    end

    @testset "functions and accumulators" begin
        A = [ones(1, 10); 1.0 -1.0 zeros(1, 8)]
        r = summarize_until_converged(
            Xoshiro(4), wsimplex, CoordinateHitAndRun(); functions = A, target_ess = 200,
            accumulators = () -> DrawHistogram([1.0; zeros(9)], 0:0.1:1),
        )
        # the sum of the coordinates is Beta(10, 1), of mean 10 / 11; x₁ - x₂ has mean 0
        d = r.diagnostics
        @test abs(d.mean[1] - 10 / 11) < 5 * d.mcse_mean[1]
        @test abs(d.mean[2]) < 5 * d.mcse_mean[2]
        @test all(h -> sum(h.counts) + h.outside == r.n, r.accumulators)
        # the final states continue the chains
        @test length(r.states) == 4
        foreach_draw([x -> nothing for _ in 1:4], Xoshiro(1), wsimplex, CoordinateHitAndRun(), MCMCSerial(), 10; initial_state = r.states)
    end

    @testset "a run that cannot converge warns" begin
        r = @test_logs (:warn,) match_mode = :any summarize_until_converged(
            Xoshiro(5), wsimplex, HitAndRun(); target_ess = 10^9, n = 100, max_n = 400,
        )
        @test !r.converged
        @test r.n == 400
    end
end
