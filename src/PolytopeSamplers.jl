module PolytopeSamplers

using AbstractMCMC: AbstractMCMC, AbstractMCMCEnsemble, AbstractModel, AbstractSampler,
    MCMCDistributed, MCMCSerial, MCMCThreads, sample
using HiGHS: HiGHS
using LogDensityProblems: LogDensityProblems, LogDensityOrder
using JuMP: @constraint, @objective, @variable, AffExpr, DUAL_INFEASIBLE, FEASIBLE_POINT, INFEASIBLE,
    INFEASIBLE_OR_UNBOUNDED,
    MAX_SENSE, MIN_SENSE, MOI, Model, OPTIMAL,
    add_to_expression!, backend, delete, delete_lower_bound, delete_upper_bound, get_attribute, is_solved_and_feasible, optimize!,
    primal_status, set_attribute, set_lower_bound, set_normalized_rhs, set_silent, set_time_limit_sec, set_upper_bound,
    solver_name,
    termination_status, time_limit_sec, unsafe_backend, value
using LinearAlgebra: LAPACK, Cholesky, Diagonal, Hermitian, I, Symmetric, UpperTriangular, cholesky, cholesky!, diag, dot, eigen, eigvals, isposdef, issuccess, ldiv!, lmul!, logdet, mul!, norm,
    ColumnNorm, normalize!, nullspace, pinv, qr, rank, rdiv!, svd, svdvals, transpose!
using SHA: SHA2_256_CTX, digest!, update!
using Serialization: deserialize, serialize
using SparseArrays: SparseMatrixCSC, issparse, nonzeros, nzrange, rowvals, sparse
using Random: AbstractRNG, Xoshiro, default_rng, randexp, randn!, seed!
# FFTW implements the FFTs of MCMCDiagnosticTools' FFTAutocovMethod
using FFTW: FFTW
using MCMCDiagnosticTools: FFTAutocovMethod, ess_rhat, mcse
using Statistics: mean, quantile, std

include("polytope.jl")
export Polytope, isfeasible, least_distance

include("lim.jl")
export LIM

include("rounding.jl")
include("warmup.jl")
export ranges, warmup
public Warmup, dimension

include("sparse_warmup.jl")
export sparse_warmup
public SparseWarmup

include("projection.jl")
export projection

include("density.jl")
export ExponentialTarget, GaussianTarget, LeastSquaresTarget, Target

include("sampler.jl")
include("billiard.jl")
include("sparse_billiard.jl")
include("barrier.jl")
include("crhmc.jl")
include("sparse_crhmc.jl")
export ACHR, BilliardWalk, CoordinateHitAndRun, CRHMC, DikinWalk, HitAndRun, VaidyaWalk
export MCMCDistributed, MCMCSerial, MCMCThreads, sample

include("progress.jl")
include("streaming.jl")
export foreach_draw, read_draws, write_draws
public AbstractHitAndRun, PolytopeSampler

include("diagnostics.jl")
export diagnostics

include("tables.jl")
export drawtable, summarytable

include("archive.jl")
export read_archive, write_archive
public constraint_hash

include("checkpoint.jl")
export load_checkpoint, load_warmup, save_checkpoint, save_warmup

include("adaptive.jl")
export mmcs, sample_until_converged

include("online.jl")
export DrawHistogram, OnlineSummary, summarize_until_converged

include("volume.jl")
export volume

include("overlap.jl")
export retained_fraction

# A hint for `write_draws` and `read_draws` without their extension
function __init__()
    Base.Experimental.register_error_hint(MethodError) do io, exc, _, _
        exc.f in (write_draws, read_draws) && print(io, "\n$(exc.f) needs Arrow.jl: run `using Arrow`.")
        exc.f in (write_archive, read_archive) && print(io, "\n$(exc.f) needs Parquet2.jl: run `using Parquet2`.")
    end
    return
end

end
