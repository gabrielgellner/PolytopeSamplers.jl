using PolytopeSamplers: BilliardWalk, GaussianTarget, HitAndRun, MCMCSerial, Polytope, diagnostics, drawtable,
    read_draws, sample, summarytable, warmup, write_draws
using Arrow: Arrow
using CSV: CSV
using Random: Xoshiro

const triangle = Polytope([0.0, 0.0], [1.0, 1.0]; A = [1.0 1.0], b = [1.5])
const chains = sample(Xoshiro(1), triangle, BilliardWalk(), MCMCSerial(), 30, 3)

# The chains of a wide table, one matrix per chain
function unwide(t, names)
    return [permutedims(reduce(hcat, [getproperty(t, Symbol(nm))[t.chain .== j] for nm in names])) for j in 1:maximum(t.chain)]
end

@testset "tables" begin
    @testset "wide form" begin
        t = drawtable(chains; names = ["a", "b"])
        @test keys(t) == (:chain, :iteration, :a, :b)
        @test t.chain == repeat(1:3; inner = 30)
        @test t.iteration == repeat(1:30, 3)
        @test unwide(t, ["a", "b"]) == chains
        @test keys(drawtable(chains[1])) == (:chain, :iteration, Symbol("x[1]"), Symbol("x[2]"))
    end

    @testset "long form" begin
        t = drawtable(chains; long = true)
        @test keys(t) == (:chain, :iteration, :variable, :value)
        @test length(t.value) == 3 * 30 * 2
        rows = (t.chain .== 2) .& (t.iteration .== 7) .& (t.variable .== "x[2]")
        @test t.value[rows] == [chains[2][2, 7]]
    end

    @testset "round trips through CSV and Arrow" begin
        dir = mktempdir()
        t = drawtable(chains)
        names = ["x[1]", "x[2]"]
        CSV.write(joinpath(dir, "draws.csv"), t)
        @test unwide(CSV.File(joinpath(dir, "draws.csv")), names) == chains
        Arrow.write(joinpath(dir, "draws.arrow"), t)
        @test unwide(Arrow.Table(joinpath(dir, "draws.arrow")), names) == chains
        long = drawtable(chains; long = true)
        CSV.write(joinpath(dir, "long.csv"), long)
        f = CSV.File(joinpath(dir, "long.csv"))
        @test collect(f.value) == long.value
        @test collect(f.variable) == long.variable
    end

    @testset "the iterations and statistics of read_draws" begin
        path = joinpath(mktempdir(), "draws.arrow")
        target = GaussianTarget(triangle, [0.5, 0.5], [0.1 0.0; 0.0 0.1])
        write_draws(path, Xoshiro(2), target, HitAndRun(), MCMCSerial(), 20, 2; thinning = 2, stats = true, block = 6)
        r = read_draws(path)
        t = drawtable(r.chains; r.names, r.iterations, r.stats)
        @test keys(t) == (:chain, :iteration, Symbol("x[1]"), Symbol("x[2]"), :lp)
        @test t.iteration == repeat(1:2:39, 2)
        @test t.lp == [r.stats[1].lp; r.stats[2].lp]
    end

    @testset "diagnostics" begin
        d = diagnostics(chains)
        s = summarytable(d; names = ["a", "b"])
        @test keys(s) == (:variable, :mean, :std, :mcse_mean, :mcse_std, :ess, :rhat)
        @test s.variable == ["a", "b"]
        @test s.ess == d.ess
        path = joinpath(mktempdir(), "summary.csv")
        CSV.write(path, s)
        @test collect(CSV.File(path).mean) == d.mean
    end

    @testset "argument checks" begin
        @test_throws DimensionMismatch drawtable(chains; names = ["a"])
        @test_throws DimensionMismatch drawtable(chains; iterations = [1:30])
        @test_throws DimensionMismatch drawtable([chains[1], ones(3, 30)])
        @test_throws ArgumentError drawtable(chains; names = ["chain", "b"])
        @test_throws ArgumentError drawtable(typeof(chains[1])[])
        @test_throws DimensionMismatch summarytable(diagnostics(chains); names = ["a"])
    end
end
