"""
    DikinWalk(; r = 0.5)

The Gaussian Dikin walk (Sachdeva & Vishnoi 2016; Chen, Dwivedi, Wainwright & Yu 2018), a
variant of the Dikin walk of Kannan & Narayanan (2012), which proposes uniformly from the
Dikin ellipsoid: each step proposes a Gaussian move shaped by the Dikin ellipsoid of the log
barrier at the current point, `N(z, (r²/k) H(z)⁻¹)` with
`H(z) = Gᵀ S⁻² G` for slacks `S`, and accepts it by a Metropolis filter, so the chain has the
uniform distribution as its stationary distribution, or the density of a [`Target`](@ref),
whose log density joins the Metropolis ratio. The walk is affine-invariant, so it needs no
rounding, and it has a mixing bound of `O(mk)` steps from a warm start for `m` constraints
in `k` dimensions, whatever the shape of the polytope. A step costs `O(mk²)`. On rounded
simplices of 10 to 80 dimensions it needed 660 to 6200 steps per effective sample, 170 to
900 times the [`BilliardWalk`](@ref); use it as an independent check, or when rounding is
not available.

Chen, Y., Dwivedi, R., Wainwright, M. J. & Yu, B. (2018). Fast MCMC sampling algorithms on
polytopes. Journal of Machine Learning Research 19, 1–86.
<https://jmlr.org/papers/v19/18-158.html>

Kannan, R. & Narayanan, H. (2012). Random walks on polytopes and an affine interior point
method for linear programming. Mathematics of Operations Research 37, 1–20.
<https://doi.org/10.1287/moor.1110.0519>

Sachdeva, S. & Vishnoi, N. K. (2016). The mixing time of the Dikin walk in a polytope: a
simple proof. Operations Research Letters 44, 630–634.
<https://doi.org/10.1016/j.orl.2016.07.005>
"""
struct DikinWalk <: PolytopeSampler
    r::Float64
    function DikinWalk(r)
        r > 0 || throw(ArgumentError("r must be positive, got $r"))
        return new(r)
    end
end
DikinWalk(; r::Real = 0.5) = DikinWalk(Float64(r))

"""
    VaidyaWalk(; r = 0.7)

The Vaidya walk (Chen, Dwivedi, Wainwright & Yu 2018): the [`DikinWalk`](@ref) with each
constraint weighted by its leverage score plus `k/m` (Vaidya's volumetric barrier), and
proposals `N(z, (r²/√(km)) H(z)⁻¹)`. Its moves per effective sample grow as `O(m^½ k^1.5)`
instead of `O(mk)`, which helps when there are many more constraints than dimensions; a step
costs about twice a Dikin step. The default `r = 0.7` is the value of polytopewalk's tests
(its Python default is 0.5); on a 20-dimensional cube and simplex, `r` from 0.5 to 1.2
changed the smallest ESS by less than a factor of 2.

Chen, Y., Dwivedi, R., Wainwright, M. J. & Yu, B. (2018). Fast MCMC sampling algorithms on
polytopes. Journal of Machine Learning Research 19, 1–86.
<https://jmlr.org/papers/v19/18-158.html>
"""
struct VaidyaWalk <: PolytopeSampler
    r::Float64
    function VaidyaWalk(r)
        r > 0 || throw(ArgumentError("r must be positive, got $r"))
        return new(r)
    end
end
VaidyaWalk(; r::Real = 0.7) = VaidyaWalk(Float64(r))

const BarrierWalk = Union{DikinWalk, VaidyaWalk}

Base.show(io::IO, m::DikinWalk) = print(io, "DikinWalk(", m.r == 0.5 ? "" : "r = $(m.r)", ")")
Base.show(io::IO, m::VaidyaWalk) = print(io, "VaidyaWalk(", m.r == 0.7 ? "" : "r = $(m.r)", ")")

# The state of a barrier walk, with the Cholesky factor of the barrier Hessian at the current
# point, so that a step factors only at the proposal
mutable struct BarrierState{M <: BarrierWalk, D}
    const method::M
    const warmup::Warmup
    const density::D # nothing for the uniform distribution
    logp::Float64 # log density at z
    const z::Vector{Float64}
    const x::Vector{Float64}
    const zprop::Vector{Float64}
    const slack::Vector{Float64}
    const slackprop::Vector{Float64}
    const step::Vector{Float64} # proposed move
    const work::Vector{Float64}
    const B::Matrix{Float64} # S⁻¹ G, rows scaled for the Vaidya weights
    const K::Matrix{Float64} # Bᵀ B, for leverage scores
    const σ::Vector{Float64} # leverage scores
    const X::Matrix{Float64} # U⁻ᵀ Bᵀ, for leverage scores
    U::Matrix{Float64} # upper Cholesky factor of H at z
    Uprop::Matrix{Float64} # the same at the proposal
    logdet::Float64 # half the log-determinant of H at z
    const scale::Float64 # √D, the proposal scale
    ready::Bool # whether U and logdet belong to z
    proposed::Int
    accepted::Int
    last_accepted::Bool
end

chain_state(method::BarrierWalk, t::Target) = barrier_state(method, t.warmup, chain_density(t))
chain_state(method::BarrierWalk, w::Warmup) = barrier_state(method, w, nothing)

AbstractMCMC.getparams(c::BarrierState) = copy(c.x)
function AbstractMCMC.getstats(c::BarrierState{<:BarrierWalk, Nothing})
    return (; is_accept = c.last_accepted, acceptance_rate = c.accepted / max(c.proposed, 1))
end
function AbstractMCMC.getstats(c::BarrierState)
    return (; lp = c.logp, is_accept = c.last_accepted, acceptance_rate = c.accepted / max(c.proposed, 1))
end

# The variance `D` of the proposal `z + √D U⁻¹ ξ` (polytopewalk's `r²/k` and `r²/√(km)`)
proposal_variance(method::DikinWalk, k, m) = method.r^2 / k
proposal_variance(method::VaidyaWalk, k, m) = method.r^2 / sqrt(k * m)

state_density(c::BarrierState) = c.density

function barrier_state(method::BarrierWalk, w::Warmup, density)
    k = dimension(w)
    m = length(w.h)
    D = proposal_variance(method, k, m)
    return BarrierState(
        method, w, density, 0.0, zeros(k), copy(w.center), zeros(k), copy(w.h), zeros(m), zeros(k), zeros(k),
        zeros(m, k), zeros(k, k), zeros(m), zeros(k, m), zeros(k, k), zeros(k, k), 0.0, sqrt(D), false,
        0, 0, false,
    )
end

# The linear algebra of the log barrier `-Σ log sᵢ` at slacks `s = h - G z`, shared by the
# barrier walks and CRHMC: its Hessian `Gᵀ S⁻² G = BᵀB` for `B = S⁻¹ G`, the Cholesky factor
# of that Gram matrix, and the leverage scores of the rows of `B`.

# Slacks `h - G z` into `s`; whether all are positive
function slacks!(s, G, h, z)
    mul!(s, G, z)
    ok = true
    for i in eachindex(s)
        s[i] = h[i] - s[i]
        ok &= s[i] > 0
    end
    return ok
end

# The slacks of `z` in `s`, after moving `z` toward the center when one is not positive
function start_inside!(z, s, G, h)
    slacks!(s, G, h, z) && return s
    move_inside!(z, s, h) && slacks!(s, G, h, z)
    return s
end

# `B = S⁻¹ G`, each row of `G` divided by its slack
function scaled_rows!(B, G, s)
    m, k = size(G)
    for j in 1:k, i in 1:m
        B[i, j] = G[i, j] / s[i]
    end
    return B
end

# Factor `BᵀB + ridge I` into the upper triangle of `U`; return half its log-determinant, or
# -Inf if the factorization fails
function factor_gram!(U, B, ridge = 0.0)
    mul!(U, B', B)
    for j in axes(U, 1)
        U[j, j] += ridge
    end
    issuccess(cholesky!(Hermitian(U, :U); check = false)) || return -Inf
    logdet = 0.0
    for j in axes(U, 1)
        logdet += log(U[j, j])
    end
    return logdet
end

# The leverage scores `σᵢ = bᵢᵀ (BᵀB)⁻¹ bᵢ = ‖U⁻ᵀ bᵢ‖²` of the rows of `B`, for the upper
# factor `U` of `BᵀB`, into `σ`, with `X` a k × m buffer
function leverage_scores!(σ, X, U, B)
    transpose!(X, B)
    ldiv!(UpperTriangular(U)', X)
    m, k = size(B)
    for i in 1:m
        v = 0.0
        for j in 1:k
            v += X[j, i]^2
        end
        σ[i] = v
    end
    return σ
end

# Factor the barrier Hessian at slacks `s` into the upper triangle of `U`; return half its
# log-determinant, or -Inf if the factorization fails. The Vaidya walk scales the rows of
# `S⁻¹ G` by `√(σᵢ + k/m)` first.
function factor_hessian!(U, c::BarrierState, s)
    B = scaled_rows!(c.B, c.warmup.G, s)
    if c.method isa VaidyaWalk
        m, k = size(B)
        isfinite(factor_gram!(c.K, B)) || return -Inf
        leverage_scores!(c.σ, c.X, c.K, B)
        for i in 1:m
            weight = sqrt(c.σ[i] + k / m)
            for j in 1:k
                B[i, j] *= weight
            end
        end
    end
    return factor_gram!(U, B)
end

# ‖U v‖² for the upper factor `U`, the quadratic form vᵀ H v
function quadratic_form!(work, U, v)
    copyto!(work, v)
    lmul!(UpperTriangular(U), work)
    return sum(abs2, work)
end

# Adapted from polytopewalk, src/dense/BarrierWalk.cpp, DikinWalk.cpp and VaidyaWalk.cpp
# (commit 39c7183, MIT; Copyright (c) 2023 Yuansi Chen, Benny Sun): the barrier weights, the
# proposal scales and the Metropolis ratio. The proposal solves `U y = ξ` for the upper
# factor `H = UᵀU`, so that it has covariance `H⁻¹`; polytopewalk solves with the lower
# factor `L = Uᵀ`, which gives covariance `L⁻¹L⁻ᵀ` while its Metropolis ratio assumes `H⁻¹`.
# hops also solves with the lower factor (DikinProposal.hpp), but its ratio uses the same
# metric `LᵀL`, so hops is a valid chain whose metric is not the Dikin ellipsoid.
# Like polytopewalk, and unlike volesti, the chain is not lazy.
# A John or Lee–Sidford walk added here must compute its weights from the same starting
# weights at every point, or iterate to about 1e-10: polytopewalk (JohnWalk.cpp,
# DikinLSWalk.cpp) and volesti (john_walker.h) start from the previous call's weights and
# stop at 1e-5, which makes the metric depend on the chain's history and breaks the ratio.
function step!(rng::AbstractRNG, c::BarrierState)
    k = length(c.z)
    k == 0 && return update_x!(c)
    w = c.warmup
    if !c.ready
        start_inside!(c.z, c.slack, w.G, w.h)
        c.logdet = factor_hessian!(c.U, c, c.slack)
        isfinite(c.logdet) || throw(ArgumentError("the chain must start strictly inside the polytope"))
        c.logp = start_logdensity(c.density, c.z)
        c.ready = true
    end
    randn!(rng, c.step)
    # ‖U step‖² = scale² ‖ξ‖² for step = scale U⁻¹ ξ, so the forward term of the Metropolis
    # ratio needs no triangular multiply
    qz = sum(abs2, c.step) / 2
    ldiv!(UpperTriangular(c.U), c.step)
    c.step .*= c.scale
    for i in eachindex(c.z)
        c.zprop[i] = c.z[i] + c.step[i]
    end
    inside = slacks!(c.slackprop, w.G, w.h, c.zprop)
    c.proposed += 1
    c.last_accepted = false
    if inside
        logdet = factor_hessian!(c.Uprop, c, c.slackprop)
        if isfinite(logdet)
            qprop = quadratic_form!(c.work, c.Uprop, c.step) / (2 * c.scale^2)
            logp = logdensity_or_zero(c.density, c.zprop)
            logα = logp - c.logp + logdet - c.logdet - (qprop - qz)
            if log(rand(rng)) < logα
                c.logp = logp
                copyto!(c.z, c.zprop)
                copyto!(c.slack, c.slackprop)
                c.U, c.Uprop = c.Uprop, c.U
                c.logdet = logdet
                c.accepted += 1
                c.last_accepted = true
            end
        end
    end
    return update_x!(c)
end
