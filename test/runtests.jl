using PolytopeSamplers
using Test
using Aqua
using ExplicitImports: test_explicit_imports
using AbstractMCMC: AbstractMCMC

AbstractMCMC.setprogress!(false)

# Each test file runs in a module of its own, with the shared helpers, so that the names it
# defines at top level do not leak into the files after it
function include_test(file)
    # a `module` expression, unlike `Module()`, defines `include` and `eval` in the module
    m = Core.eval(Main, Expr(:module, true, Symbol(first(splitext(file)), "_tests"), Expr(:block)))
    Base.include(m, joinpath(@__DIR__, "helpers.jl"))
    Base.include(m, joinpath(@__DIR__, file))
    return m
end

@testset "PolytopeSamplers.jl" begin
    @testset "Aqua" begin
        Aqua.test_all(PolytopeSamplers)
    end
    @testset "ExplicitImports" begin
        # HiGHS documents `HiGHS.Optimizer` as its JuMP entry point, MathOptInterface
        # documents `MOI.set` and `MOI.RawOptimizerAttribute` for solver options, and
        # AbstractMCMC documents `step`, `bundle_samples`, `getparams`, `getstats` and its
        # abstract types as the interface for samplers, and Julia documents
        # `Base.Experimental.register_error_hint` for the hint that `write_draws` needs Arrow,
        # and LinearAlgebra documents its `LAPACK` wrappers (`potrf!`, `potrs!`, `potri!`, used
        # by the sparse CRHMC to factor in place), but none declares them `public`
        test_explicit_imports(
            PolytopeSamplers;
            all_explicit_imports_are_public = (;
                ignore = (:AbstractMCMCEnsemble, :AbstractModel, :AbstractSampler),
            ),
            all_qualified_accesses_are_public = (;
                ignore = (:Optimizer, :RawOptimizerAttribute, :set, :step, :bundle_samples, :getparams, :getstats, :Experimental, :register_error_hint, :potrf!, :potrs!, :potri!),
            ),
        )
    end
    @testset "$file" for file in (
            "polytope.jl", "lim.jl", "warmup.jl", "sampler.jl", "diagnostics.jl", "correctness.jl",
            "adaptive.jl", "streaming.jl", "arrow.jl", "tables.jl", "archive.jl", "checkpoint.jl", "online.jl", "progress.jl", "crhmc.jl", "density.jl", "volume.jl", "overlap.jl", "projection.jl", "sparse.jl",
        )
        include_test(file)
    end
end
