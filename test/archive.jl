using PolytopeSamplers: PolytopeSamplers, BilliardWalk, GaussianTarget, HitAndRun, MCMCSerial, Polytope,
    diagnostics, read_archive, read_draws, sample, warmup, write_archive, write_draws
using Arrow: Arrow
using Parquet2: Parquet2
using Random: Xoshiro

const triangle = Polytope([0.0, 0.0], [1.0, 1.0]; A = [1.0 1.0], b = [1.5])
const wtri = warmup(Xoshiro(1), triangle)

@testset "Parquet archives" begin
    @testset "constraint hash" begin
        h = PolytopeSamplers.constraint_hash(triangle)
        @test length(h) == 64
        @test h == PolytopeSamplers.constraint_hash(Polytope([0.0, 0.0], [1.0, 1.0]; A = [1.0 1.0], b = [1.5]))
        @test h == PolytopeSamplers.constraint_hash(Polytope([-0.0, 0.0], [1.0, 1.0]; A = [1.0 1.0], b = [1.5]))
        @test h != PolytopeSamplers.constraint_hash(Polytope([0.0, 0.0], [1.0, 1.0]; A = [1.0 1.0], b = [1.4]))
        # the sizes count: the same numbers as one equality instead of one inequality
        @test h != PolytopeSamplers.constraint_hash(Polytope([0.0, 0.0], [1.0, 1.0]; C = [1.0 1.0], d = [1.5]))
        @test PolytopeSamplers.constraint_hash(wtri) == h
    end

    @testset "a run round trips with its metadata" begin
        path = joinpath(mktempdir(), "run.parquet")
        chains = sample(Xoshiro(2), wtri, BilliardWalk(), MCMCSerial(), 40, 3)
        write_archive(path, chains; names = ["a", "b"], model = wtri, metadata = Dict("seed" => 2, "method" => "BilliardWalk()"))
        r = read_archive(path; model = triangle)
        @test r.chains == chains
        @test r.iterations == fill(collect(1:40), 3)
        @test r.names == ["a", "b"]
        @test r.stats === nothing
        m = r.metadata
        @test m["seed"] == "2"
        @test m["method"] == "BilliardWalk()"
        @test m["nchains"] == "3"
        @test m["npoints"] == "40,40,40"
        @test m["polytope_sha256"] == PolytopeSamplers.constraint_hash(triangle)
        @test m["warmup_dimension"] == "2"
        @test parse(Float64, m["min_ess"]) == diagnostics(chains).min_ess
        @test m["PolytopeSamplers"] == string(pkgversion(PolytopeSamplers))
        # one row group per chain
        @test length(Parquet2.Dataset(path)) == 3
    end

    @testset "the hash is checked against a polytope" begin
        path = joinpath(mktempdir(), "run.parquet")
        X = sample(Xoshiro(2), wtri, HitAndRun(), 20)
        write_archive(path, X; model = triangle)
        other = Polytope([0.0, 0.0], [1.0, 1.0]; A = [1.0 1.0], b = [1.4])
        @test_throws ArgumentError read_archive(path; model = other)
        @test read_archive(path; model = wtri).chains == [X]
        write_archive(path, X)
        @test_throws ArgumentError read_archive(path; model = triangle)
        @test read_archive(path).chains == [X]
    end

    @testset "an Arrow stream converted when the run ends" begin
        dir = mktempdir()
        t = GaussianTarget(triangle, [0.5, 0.5], [0.1 0.0; 0.0 0.1])
        write_draws(joinpath(dir, "run.arrow"), Xoshiro(3), t, HitAndRun(), MCMCSerial(), 25, 2; thinning = 2, stats = true, block = 7)
        r = read_draws(joinpath(dir, "run.arrow"))
        write_archive(joinpath(dir, "run.parquet"), r.chains; r.names, r.iterations, r.stats, model = t, r.metadata)
        a = read_archive(joinpath(dir, "run.parquet"); model = triangle)
        @test a.chains == r.chains
        @test a.iterations == r.iterations
        @test a.stats[2].lp == r.stats[2].lp
        @test a.metadata["thinning"] == "2"
        @test a.metadata["method"] == "HitAndRun()"
    end

    @testset "chains of different lengths" begin
        path = joinpath(mktempdir(), "run.parquet")
        chains = [ones(2, 5), zeros(2, 3)]
        write_archive(path, chains)
        r = read_archive(path)
        @test r.chains == chains
        @test !haskey(r.metadata, "min_ess")
    end
end
