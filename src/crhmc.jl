"""
    CRHMC(; initial_step_size = 0.2, effective_step_size = 1.0, max_ode_steps = 30,
          implicit_tol = 1e-5)

Constrained Riemannian Hamiltonian Monte Carlo (Kook, Lee, Shen & Vempala 2022): Hamiltonian
dynamics in the metric of the log barrier, which slows the chain down only in the
directions in which a facet is near, so it takes long steps through the whole polytope.

CRHMC writes the polytope as `{x : A x = b, l ≤ x ≤ u}` with a diagonal barrier metric
projected onto `A x = b`, which keeps large sparse problems cheap. Here the dynamics run in
the coordinates `z` of the [`Warmup`](@ref): with slacks `s = h - G z` as the bounded
variables, the projected metric is `g(z) = Gᵀ S⁻² G`, the Hessian of the log barrier of
`G z ≤ h`, and the Hamiltonian is

    H(z, p) = ½ log det g(z) + ½ pᵀ g(z)⁻¹ p,

minus the log density for a [`Target`](@ref).

On a [`SparseWarmup`](@ref) the dynamics run in all `n` variables, as in the reference: the
metric `Gᵀ S⁻² G` is block diagonal over the variables that share an inequality, the
equalities `E y = 0` enter through `W = E g⁻¹ Eᵀ`, and the Hamiltonian gains `½ log det W`.
A step then costs `O(m + n)` per implicit iteration and a dense factor of the `p × p`
matrix `W` for `p` equalities, with no `k × k` matrix. Only the uniform distribution is
sampled on a `SparseWarmup`.

Each step refreshes the momentum partially (`p ← √μ p + √(1 - μ) g^½ ξ` with
`μ = 1 - h / effective_step_size`), takes one step of the Strang splitting of the
potential and kinetic parts, solving the kinetic part by the implicit midpoint rule with
fixed-point iterations (up to `max_ode_steps`, to a local-norm tolerance `implicit_tol`),
and accepts by a Metropolis filter on `H`; a rejection reverses the momentum. The step size
`h` grows from 0.001 to `initial_step_size` over the first 10 effective steps, then shrinks
by a factor of 1.1 whenever rejections, failed integrations or integration effort exceed
their targets, as in the reference implementation. The first step runs the growth phase
to its end, about 450 steps, and returns the first point after it: the points of that
phase, taken at small step sizes, are as correlated as their number suggests, and the
reference discards them too. The acceptance rate counts the steps after it. A step factors the `k × k` metric once
or twice, `O(mk² + k³)` each, and each implicit iteration costs `O(mk)`.

The metric is affine-invariant, so in exact arithmetic the chain behaves the same in any
coordinates, but its condition number grows as the square of the polytope's aspect ratio,
and badly scaled polytopes need the default rounding: on a rotated box with sides from
1e-3 to 1e3 without rounding, chains reached points 1e-6 from a facet where every
integration failed, and stayed there.

The preprocessing of volesti's CRHMC (`crhmc_problem.h`: rescaling, dependent rows, fixed
and collapsed variables, repeated until nothing changes) is done by [`warmup`](@ref), whose
coordinates CRHMC runs in. volesti also bounds infinite bounds at ±1e7 for the barrier;
`warmup` rejects unbounded polytopes instead.

A step whose implicit integration does not converge is rejected. As failures happen more
often near the boundary, they could bias the chain toward the interior; the metric is
refactored during slow integrations to keep them rare. They were 0.2% of steps on a
20-dimensional cube, 0.9% on a 50-dimensional simplex and 4% on a food web with 257
dimensions, where the means and standard deviations of all 282 coordinates still agreed
with coordinate hit-and-run (root mean square z-scores 0.95 and 1.07, none above 3).

The barrier has unit weights. PolytopeSamplerMatlab weights each constraint, starting from
Lewis weights, so that many constraints do not shrink the steps; here 4000 random
constraints at distance 6 around the cube `[-1, 1]³⁰` lowered the smallest ESS of 4 chains of
4000 steps only from 566 to 427, as distant constraints add little to the barrier, and
[`warmup`](@ref) removes redundant ones.

PolytopeSamplerMatlab also adds the Hessian of the log density to the metric. For a
[`GaussianTarget`](@ref) that is the constant `Tᵀ Q T`; it raised the effective samples per
second 4.2 times for a Gaussian with correlation 0.99 in a box and lowered them 3.5 times
for an isotropic one with `σ = 0.05`, so the metric here is the barrier's alone.

Kook, Y., Lee, Y. T., Shen, R. & Vempala, S. S. (2022). Sampling with Riemannian Hamiltonian
Monte Carlo in a constrained space. Advances in Neural Information Processing Systems 35.
<https://arxiv.org/abs/2202.01908>
"""
struct CRHMC <: PolytopeSampler
    initial_step_size::Float64
    effective_step_size::Float64
    max_ode_steps::Int
    implicit_tol::Float64
    function CRHMC(initial_step_size, effective_step_size, max_ode_steps, implicit_tol)
        initial_step_size > 0 || throw(ArgumentError("initial_step_size must be positive"))
        effective_step_size > 0 || throw(ArgumentError("effective_step_size must be positive"))
        max_ode_steps >= 1 || throw(ArgumentError("max_ode_steps must be positive"))
        implicit_tol > 0 || throw(ArgumentError("implicit_tol must be positive"))
        return new(initial_step_size, effective_step_size, max_ode_steps, implicit_tol)
    end
end

function CRHMC(;
        initial_step_size::Real = 0.2, effective_step_size::Real = 1.0,
        max_ode_steps::Integer = 30, implicit_tol::Real = 1.0e-5,
    )
    return CRHMC(initial_step_size, effective_step_size, max_ode_steps, implicit_tol)
end

Base.show(io::IO, ::CRHMC) = print(io, "CRHMC()")

# Settings of the step size adaptation, from the defaults of PolytopeSamplerMatlab
const CRHMC_WARMUP = 10 # effective steps over which the step size grows
const CRHMC_MAX_BAD = 10 # consecutive bad steps before shrinking
const CRHMC_TARGET_ODE = 10 # average implicit iterations per step before shrinking
const CRHMC_SHRINK = 1.1
const CRHMC_MIN_STEP = 1.0e-3
# Steps after which the growth phase of the step size ends at the latest
const CRHMC_MAX_WARMUP = 100_000
# Iterations of the implicit midpoint rule between refactorizations of the metric
const CRHMC_REFACTOR = 5
# Ridge added to the metric against exact singularity; it is below rounding on the diagonal
# of `Bᵀ B`, at least the smallest `1/s²`. PolytopeSamplerMatlab sets `extraHessian = 1e-20`
# in default_options.m, but its DynamicRegularizer module raises it to 1 and then lowers it
# to `0.5 / (n · bound²)` for each variable's bound (DynamicRegularizer.m:10-20), a ridge
# that keeps its unbounded variables proper; `warmup` rejects unbounded polytopes, so no
# such ridge is needed here. The metric is factored from `Bᵀ B`, which squares the condition number of `B = S⁻¹ G`;
# PolytopeSamplerMatlab redoes an inaccurate factorization in double-double. On a rotated box
# with sides from 1e-3 to 1e3 without rounding, 28% of factors had a squared diagonal ratio
# above 1e10 and 3 of 20 000 failed; with the default rounding none did, so a failure
# rejects the step.
const CRHMC_RIDGE = 1.0e-20

# The integrator, Metropolis filter and step-size rules below work on any state with the
# fields of `CRHMCState` that they use, and reach the metric through `metric!`,
# `grad_potential!`, `hamiltonian`, `refresh_momentum!`, `midpoint_velocity!`, `project!` and
# `constraints`. `CRHMCState` holds the dense metric of a `Warmup`.
abstract type AbstractCRHMCState end

mutable struct CRHMCState{D} <: AbstractCRHMCState
    const method::CRHMC
    const warmup::Warmup
    const density::D # nothing for the uniform distribution
    const z::Vector{Float64}
    const x::Vector{Float64}
    const p::Vector{Float64} # momentum
    # integrator
    const z1::Vector{Float64}
    const p1::Vector{Float64}
    const z2::Vector{Float64}
    const p2::Vector{Float64}
    const zmid::Vector{Float64}
    const pmid::Vector{Float64}
    const zold::Vector{Float64}
    const dKdz::Vector{Float64}
    const dKdp::Vector{Float64}
    const dU::Vector{Float64}
    const dU_z::Vector{Float64} # point at which dU was computed
    const dU0::Vector{Float64} # ∇U at `dU0_z`, kept when a proposal overwrites dU
    const dU0_z::Vector{Float64}
    const work::Vector{Float64}
    const w::Vector{Float64} # ≈ g(zmid)⁻¹ pmid, refined once per iteration
    const smid::Vector{Float64} # slacks at zmid
    const Gd::Vector{Float64}
    # metric at `metric_z`
    const metric_z::Vector{Float64}
    const s::Vector{Float64} # slacks h - G z
    const Gw::Vector{Float64}
    const B::Matrix{Float64} # S⁻¹ G
    const U::Matrix{Float64} # upper Cholesky factor of g
    const X::Matrix{Float64} # U⁻ᵀ Bᵀ, for leverage scores
    logdet::Float64 # ½ log det g
    metric_ok::Bool
    # log densities, so that a step evaluates ℓ only with its gradient at the proposal
    logp::Float64 # ℓ(z)
    logp_dU::Float64 # ℓ(dU_z)
    logp_dU0::Float64 # ℓ(dU0_z)
    # step size adaptation
    h::Float64
    momentum::Float64
    accumulated_momentum::Float64
    effective_steps::Float64
    warmed_up::Bool
    consecutive_bad::Int
    iter_since_shrink::Float64
    reject_since_shrink::Float64
    ode_since_shrink::Float64
    started::Bool
    stuck::Bool # steps kept failing at the smallest step size
    warned::Bool # the stuck warning was given
    proposed::Int
    accepted::Int
    last_accepted::Bool
    last_step_size::Float64 # step size of the last step
end

# Warn, once per chain, when a chain may be stuck; called outside the allocation-free step
function check_state(c::AbstractCRHMCState)
    if c.stuck && !c.warned
        c.warned = true
        @warn "CRHMC: steps keep failing at the smallest step size; the chain may be stuck. Use a rounded warmup for badly scaled polytopes; a log density that diverges at a face, such as a gamma density with shape below 1, has no smooth gradient there, and hit-and-run suits it better."
        c.stuck = false
    end
    return c
end

chain_state(method::CRHMC, w::Warmup) = crhmc_state(method, w, nothing)
state_density(c::CRHMCState) = c.density

AbstractMCMC.getparams(c::CRHMCState) = copy(c.x)
function AbstractMCMC.getstats(c::AbstractCRHMCState)
    c.density === nothing && return (;
        is_accept = c.last_accepted, acceptance_rate = c.accepted / max(c.proposed, 1),
        step_size = c.last_step_size,
    )
    return (;
        lp = c.logp, is_accept = c.last_accepted,
        acceptance_rate = c.accepted / max(c.proposed, 1), step_size = c.last_step_size,
    )
end

function chain_state(method::CRHMC, t::Target)
    density = chain_density(t)
    has_gradient(density) ||
        throw(ArgumentError("CRHMC needs the gradient of the log density; pass `gradient` to Target"))
    return crhmc_state(method, t.warmup, density)
end

function crhmc_state(method::CRHMC, w::Warmup, density)
    k = dimension(w)
    m = length(w.h)
    v() = zeros(k)
    h = CRHMC_MIN_STEP
    return CRHMCState(
        method, w, density,
        v(), copy(w.center), v(), # z, x, p
        v(), v(), v(), v(), v(), v(), v(), # z1, p1, z2, p2, zmid, pmid, zold
        v(), v(), v(), fill(NaN, k), v(), fill(NaN, k), # dKdz, dKdp, dU, dU_z, dU0, dU0_z
        v(), v(), zeros(m), zeros(m), # work, w, smid, Gd
        fill(NaN, k), zeros(m), zeros(m), # metric_z, s, Gw
        zeros(m, k), zeros(k, k), zeros(k, m), 0.0, false, # B, U, X, logdet, metric_ok
        0.0, 0.0, 0.0, # logp, logp_dU, logp_dU0
        h, 1 - min(1, h / method.effective_step_size), 0.0, 0.0, false, # h, momentum, …
        0, 0.0, 0.0, 0.0, false, false, false, 0, 0, false, NaN,
    )
end

# The constraints `G z ≤ h` in the coordinates of the chain
constraints(c::CRHMCState) = (c.warmup.G, c.warmup.h)

# Move a proposal onto the equalities of the coordinates; those of a `Warmup` have none
project!(::CRHMCState, z) = z

# Compute the slacks and the Cholesky factor of the metric at `z`, unless they are cached;
# return false when `z` is outside the polytope or the factorization fails
function metric!(c::CRHMCState, z)
    z == c.metric_z && return c.metric_ok
    copyto!(c.metric_z, z)
    G = c.warmup.G
    ok = slacks!(c.s, G, c.warmup.h, z)
    if ok
        logdet = factor_gram!(c.U, scaled_rows!(c.B, G, c.s), CRHMC_RIDGE)
        ok = isfinite(logdet)
        ok && (c.logdet = logdet)
    end
    c.metric_ok = ok
    return ok
end

# ∇U = Gᵀ (σ ./ s) - ∇ℓ, with σ the leverage scores of S⁻¹ G and ℓ the log density; ℓ(z),
# which comes with the gradient, goes to `c.logp_dU`
function grad_potential!(out, c::CRHMCState, z)
    metric!(c, z) || return false
    leverage_scores!(c.Gw, c.X, c.U, c.B)
    for i in eachindex(c.Gw)
        c.Gw[i] /= c.s[i]
    end
    mul!(out, c.warmup.G', c.Gw)
    c.logp_dU = c.density === nothing ? 0.0 : add_gradient_z!(out, c.density, z, -1.0)
    return true
end

# ∂K/∂p = g⁻¹ p and ∂K/∂z = -½ Dg[g⁻¹p, g⁻¹p] = -Gᵀ ((G g⁻¹ p)² ./ s³)
function grad_kinetic!(dKdp, dKdz, c::CRHMCState, z, p)
    metric!(c, z) || return false
    copyto!(dKdp, p)
    ldiv!(UpperTriangular(c.U)', dKdp)
    ldiv!(UpperTriangular(c.U), dKdp)
    mul!(c.Gw, c.warmup.G, dKdp)
    for i in eachindex(c.Gw)
        c.Gw[i] = -c.Gw[i]^2 / c.s[i]^3
    end
    mul!(dKdz, c.warmup.G', c.Gw)
    return true
end

# H(z, p) = -ℓ(z) + ½ log det g + ½ pᵀ g⁻¹ p, given `logp = ℓ(z)`; Inf outside the polytope
function hamiltonian(c::CRHMCState, z, p, logp = logdensity_or_zero(c.density, z))
    metric!(c, z) || return Inf
    copyto!(c.work, p)
    ldiv!(UpperTriangular(c.U)', c.work)
    return c.logdet + sum(abs2, c.work) / 2 - logp
end

# g v = Gᵀ ((G v) ./ s²) for the metric at slacks `s`, into `out`, in O(mk)
function metric_product!(out, c::CRHMCState, s, v)
    mul!(c.Gd, c.warmup.G, v)
    for i in eachindex(c.Gd)
        c.Gd[i] /= s[i]^2
    end
    mul!(out, c.warmup.G', c.Gd)
    return out
end

# `c.w ≈ g(zmid)⁻¹ pmid`, the velocity at the midpoint, refined by one solve with the factor
# of the metric, and the slacks `c.smid` at the midpoint; false when the midpoint is outside
function midpoint_velocity!(c::CRHMCState, iteration)
    slacks!(c.smid, c.warmup.G, c.warmup.h, c.zmid) || return false
    # When the refinement is slow to converge, factor the metric at the current midpoint
    # and refine with that. A step that fails to converge is rejected, and failures
    # concentrated near the boundary bias the chain toward the interior: with the
    # start-of-step factor alone, 2% of steps failed on a cube and standard deviations
    # came out 4 Monte Carlo standard errors low.
    if iteration % CRHMC_REFACTOR == 0
        metric!(c, c.zmid) || return false
    end
    U = UpperTriangular(c.U)
    metric_product!(c.work, c, c.smid, c.w)
    for i in eachindex(c.work)
        c.work[i] = c.pmid[i] - c.work[i]
    end
    ldiv!(U', c.work)
    ldiv!(U, c.work)
    for i in eachindex(c.w)
        c.w[i] += c.work[i]
    end
    return true
end

# Adapted from PolytopeSamplerMatlab, code/implicit_midpoint.m and the approxDK method of
# code/Hamiltonian.m (commit f85505c, GPL-3.0; Kook, Lee, Shen & Vempala): a half step of the
# potential, the implicit midpoint rule for the kinetic part by fixed-point iteration, and a
# half step of the potential. As in the reference, the metric is factored at the start of
# the step and each iteration refines `w ≈ g(zmid)⁻¹ pmid` by one solve with that factor,
# `w ← w + g(z)⁻¹ (pmid - g(zmid) w)`, so an iteration costs O(mk + k²) instead of a
# factorization; every `CRHMC_REFACTOR` iterations the factor is renewed at the midpoint.
# Returns the number of iterations, or 0 when the iteration fails to converge or leaves the
# polytope.
#
# The reference tests only the final point and iterates through midpoints outside the
# polytope, where the barrier's formulas still hold. Doing so here moved the failures of the
# steps that left the polytope to divergence or the iteration limit, and the number of failed
# steps stayed the same (37 against 37 of 20 000 on a cube, 331 against 327 of 8000 on a food
# web), so a midpoint outside ends the step. Refactoring whenever an update fails to halve
# took 1 to 4 factorizations per step without fewer failures.
function implicit_midpoint!(c::AbstractCRHMCState, h)
    G = first(constraints(c))
    # The gradient at the end of an accepted step is the one needed at the start of the next;
    # after a rejection it is the one kept from before the proposal
    if c.z == c.dU_z
        metric!(c, c.z) || return 0
    elseif c.z == c.dU0_z
        metric!(c, c.z) || return 0
        copyto!(c.dU, c.dU0)
        copyto!(c.dU_z, c.dU0_z)
        c.logp_dU = c.logp_dU0
    else
        grad_potential!(c.dU, c, c.z) || return 0
        copyto!(c.dU_z, c.z)
    end
    # The metric is now factored at z; the refinements below use that factor
    copyto!(c.z1, c.z)
    for i in eachindex(c.p1)
        c.p1[i] = c.p[i] - (h / 2) * c.dU[i]
    end
    copyto!(c.z2, c.z1)
    copyto!(c.p2, c.p1)
    fill!(c.w, 0.0)
    tol = c.method.implicit_tol
    for iteration in 1:c.method.max_ode_steps
        for i in eachindex(c.zmid)
            c.zmid[i] = (c.z1[i] + c.z2[i]) / 2
            c.pmid[i] = (c.p1[i] + c.p2[i]) / 2
        end
        midpoint_velocity!(c, iteration) || return 0
        # ∂K/∂z = -Gᵀ ((G w)² ./ s³) at the midpoint
        mul!(c.Gd, G, c.w)
        for i in eachindex(c.Gd)
            c.Gd[i] = -c.Gd[i]^2 / c.smid[i]^3
        end
        mul!(c.dKdz, G', c.Gd)
        for i in eachindex(c.z2)
            c.zold[i] = c.z2[i]
            c.z2[i] = c.z1[i] + h * c.w[i]
            c.p2[i] = c.p1[i] - h * c.dKdz[i]
            c.zold[i] = c.z2[i] - c.zold[i]
        end
        # ‖Δz‖² in the metric at the midpoint
        mul!(c.Gd, G, c.zold)
        dist = 0.0
        for i in eachindex(c.Gd)
            dist += (c.Gd[i] / c.smid[i])^2
        end
        dist /= h
        if dist < tol
            # Keep the gradient at z, in case the proposal is rejected
            copyto!(c.dU0, c.dU)
            copyto!(c.dU0_z, c.dU_z)
            c.logp_dU0 = c.logp_dU
            project!(c, c.z2)
            grad_potential!(c.dU, c, c.z2) || return 0
            copyto!(c.dU_z, c.z2)
            for i in eachindex(c.p2)
                c.p2[i] -= (h / 2) * c.dU[i]
            end
            return iteration
        end
        (isfinite(dist) && dist < 1.0e16) || return 0
    end
    return 0
end

# Draw p ← √μ p + √(1 - μ) Uᵀ ξ, whose fresh part has covariance g
function refresh_momentum!(rng, c::CRHMCState, μ)
    metric!(c, c.z)
    randn!(rng, c.work)
    lmul!(UpperTriangular(c.U)', c.work)
    for i in eachindex(c.p)
        c.p[i] = sqrt(μ) * c.p[i] + sqrt(1 - μ) * c.work[i]
    end
    return c.p
end

# Adapted from PolytopeSamplerMatlab, code/module/Sampler.m and
# code/module/DynamicStepSize.m (commit f85505c, GPL-3.0): the generalized HMC step with
# partial momentum refreshment and momentum reversal on rejection, and the step size
# schedule. The reference adapts the step size jointly over its parallel chains; here each
# chain adapts its own. On rejection the reference reverses the momentum from before the
# refresh; here the refreshed momentum is reversed, as in generalized HMC (Horowitz 1991):
# the refresh keeps the momentum distribution N(0, g(z)) at fixed z and the Metropolis step
# with reversal keeps the joint distribution, so their composition does.
#
# The first step runs the step size's growth phase to its end before the step it returns;
# PolytopeSamplerMatlab discards those points and resets its statistics
# (DynamicStepSize.m:42-48, MixingTimeEstimator.m:26-27). The phase ends after at most
# CRHMC_MAX_BAD consecutive bad steps, so the loop ends; CRHMC_MAX_WARMUP is a safeguard.
function step!(rng::AbstractRNG, c::AbstractCRHMCState)
    length(c.z) == 0 && return update_x!(c)
    if !c.started
        steps = 0
        while !c.warmed_up && steps < CRHMC_MAX_WARMUP
            hmc_step!(rng, c)
            steps += 1
        end
        c.proposed = 0
        c.accepted = 0
    end
    return hmc_step!(rng, c)
end

function hmc_step!(rng::AbstractRNG, c::AbstractCRHMCState)
    if !c.started
        start_inside!(c.z, c.s, constraints(c)...)
        metric!(c, c.z) || throw(ArgumentError("the chain must start strictly inside the polytope"))
        c.logp = start_logdensity(c.density, c.z)
        refresh_momentum!(rng, c, 0.0)
        c.started = true
    end
    h = c.h
    refresh_momentum!(rng, c, c.momentum)
    H1 = hamiltonian(c, c.z, c.p, c.logp)
    iterations = implicit_midpoint!(c, h)
    prob = 0.0
    if iterations > 0
        # the integrator ends with the gradient, and ℓ, at z2
        H2 = hamiltonian(c, c.z2, c.p2, c.logp_dU)
        prob = isfinite(H2) ? min(1.0, exp(H1 - H2)) : 0.0
    end
    c.proposed += 1
    accept = rand(rng) < prob
    c.last_accepted = accept
    c.last_step_size = h
    if accept
        copyto!(c.z, c.z2)
        copyto!(c.p, c.p2)
        c.logp = c.logp_dU
        c.accepted += 1
    else
        c.p .*= -1
    end
    c.accumulated_momentum = prob * c.momentum * c.accumulated_momentum + h
    accept && (c.effective_steps += h * c.accumulated_momentum)
    adapt_step_size!(c, prob, iterations == 0 ? c.method.max_ode_steps : iterations)
    return update_x!(c)
end

function adapt_step_size!(c::AbstractCRHMCState, prob, iterations)
    method = c.method
    bad = prob < 0.5 || iterations >= method.max_ode_steps
    c.consecutive_bad = bad ? c.consecutive_bad + 1 : 0
    ratio = c.effective_steps / CRHMC_WARMUP
    if ratio < 1 && !c.warmed_up && c.consecutive_bad < CRHMC_MAX_BAD
        c.h = method.initial_step_size * min(ratio + 0.01, 1.0)
        c.momentum = 1 - min(1.0, c.h / method.effective_step_size)
        return
    end
    c.warmed_up = true
    c.iter_since_shrink += 1
    c.reject_since_shrink += 1 - prob
    c.ode_since_shrink += iterations
    shifted = c.iter_since_shrink + 20 / (1 - c.momentum)
    target = (1 - c.momentum)^(2 / 3) / 4
    if c.reject_since_shrink > target * shifted || c.consecutive_bad > CRHMC_MAX_BAD ||
            c.ode_since_shrink > CRHMC_TARGET_ODE * shifted
        c.iter_since_shrink = 0.0
        c.reject_since_shrink = 0.0
        c.ode_since_shrink = 0.0
        c.consecutive_bad = 0
        c.h == CRHMC_MIN_STEP && bad && (c.stuck = true)
        c.h = max(c.h / CRHMC_SHRINK, CRHMC_MIN_STEP)
        c.momentum = 1 - min(0.999, c.h / method.effective_step_size)
    end
    # A second increment, as in DynamicStepSize.m, so that a shrink leaves the count at 1
    c.iter_since_shrink += 1
    return
end
