# The billiard walk on a SparseWarmup: the steps of `billiard.jl` in the coordinates
# `y` (`z` in the state) of all variables, with directions held in the null space of the
# equalities `E y = 0`. A reflection off facet `f` projects its normal `gᶠ` onto that null
# space, `p = gᶠ - Eᵀ u` with `u = (E Eᵀ)⁻¹ E gᶠ`, and updates the rates `G v` through the
# sparse column `G gᶠ` of `G Gᵀ` and the sparse `G Eᵀ u`. A reflection thus costs
# `O(m + n)` plus a solve with the `p × p` factor of `E Eᵀ`, with no `k × k` matrix; on food
# webs `E Eᵀ` has one row per species.

mutable struct SparseBilliardState <: AbstractBilliardState
    const method::BilliardWalk
    const warmup::SparseWarmup
    const z::Vector{Float64} # y
    const x::Vector{Float64}
    const v::Vector{Float64}
    const slack::Vector{Float64} # h - G y
    const Gv::Vector{Float64}
    const zstart::Vector{Float64}
    const c::Vector{Float64} # E gᶠ, one entry per equality
    const u::Vector{Float64} # (E Eᵀ)⁻¹ E gᶠ
    const trajectory_length::Float64
    const max_reflections::Int
    steps::Int
    reflections::Int
    abandoned::Int
    last_abandoned::Bool
    warned::Bool
end

geometry(w::SparseWarmup) = w
chain_density(::SparseWarmup) = nothing
default_method(::SparseWarmup) = BilliardWalk()

# The trajectory length defaults to `2√k r`, as on a rounded `Warmup`: the Dikin rounding
# puts a ball of radius `r ≥ 1` around the center
function chain_state(method::BilliardWalk, w::SparseWarmup)
    n, m, p = size(w.G, 2), size(w.G, 1), size(w.E, 1)
    k = dimension(w)
    L = something(method.trajectory_length, 2 * sqrt(k) * w.radius)
    return SparseBilliardState(
        method, w, zeros(n), copy(w.center), zeros(n), copy(w.h), zeros(m), zeros(n),
        zeros(p), zeros(p), L, something(method.max_reflections, 1000 * k), 0, 0, 0, false, false,
    )
end

chain_state(method::PolytopeSampler, ::SparseWarmup) =
    throw(ArgumentError("$method cannot sample a SparseWarmup; use BilliardWalk or CRHMC, or a Warmup from warmup"))

# Project `y` onto the null space of `E`, with `c` as a buffer of length `p`
function project!(w::SparseWarmup, y, c)
    isempty(c) && return y
    mul!(c, w.E, y)
    ldiv!(w.F, c)
    mul!(y, w.Et, c, -1.0, 1.0)
    return y
end

# A uniform random point of the ball of radius `w.radius` around the center within the
# affine hull, as `start_state` draws for a `Warmup`
function start_state(method::PolytopeSampler, model::SparseWarmup, rng::AbstractRNG)
    state = chain_state(method, model)
    k = dimension(model)
    if k > 0
        randn!(rng, state.z)
        project!(model, state.z, state.c)
        state.z .*= model.radius * rand(rng)^(1 / k) / norm(state.z)
    end
    return update_x!(state)
end

function start_state(method::PolytopeSampler, model::SparseWarmup, x::AbstractVector{<:Real})
    x in model.polytope || throw(ArgumentError("initial_params is outside the polytope"))
    state = chain_state(method, model)
    mul!(state.z, model.Rinv, x .- model.center)
    project!(model, state.z, state.c)
    return update_x!(state)
end

# `x = center + R y`, with fixed variables set to their bound, as the projection holds them
# only to rounding error
function sparse_point!(x, w::SparseWarmup, y)
    mul!(x, w.R, y)
    for i in eachindex(x)
        x[i] += w.center[i]
    end
    for j in w.fixed
        x[j] = w.polytope.lower[j]
    end
    return x
end

update_x!(c::SparseBilliardState) = (sparse_point!(c.x, c.warmup, c.z); c)

# The steps of `advance!(rng, ::BilliardState)`. The point is projected back onto `E y = 0`
# and its slacks recomputed at the start of every step, at the cost of one product with `G`,
# so rounding error in the reflections does not build up.
function advance!(rng::AbstractRNG, c::SparseBilliardState)
    c.reflections = 0
    c.last_abandoned = false
    c.steps += 1
    w = c.warmup
    dimension(w) == 0 && return c
    randn!(rng, c.v)
    project!(w, c.v, c.c)
    normalize!(c.v)
    project!(w, c.z, c.c)
    update_slack!(c)
    mul!(c.Gv, w.G, c.v)
    copyto!(c.zstart, c.z)
    T = randexp(rng) * c.trajectory_length
    for _ in 1:c.max_reflections
        λ, facet = first_hit(c.slack, c.Gv)
        if T <= λ
            move!(c, T)
            return c
        end
        move!(c, λ)
        T -= λ
        c.slack[facet] = 0.0
        reflect!(c, facet)
        c.reflections += 1
    end
    copyto!(c.z, c.zstart)
    update_slack!(c)
    c.abandoned += 1
    c.last_abandoned = true
    return c
end

# Reflect the direction off `facet` within the null space of `E`, and update the rates
function reflect!(c::SparseBilliardState, facet)
    w = c.warmup
    Gt, E = w.Gt, w.E
    gi, gv = rowvals(Gt), nonzeros(Gt)
    ei, ev = rowvals(E), nonzeros(E)
    fill!(c.c, 0.0)
    for k in nzrange(Gt, facet)
        j, gj = gi[k], gv[k]
        for l in nzrange(E, j)
            c.c[ei[l]] += ev[l] * gj
        end
    end
    copyto!(c.u, c.c)
    isempty(c.u) || ldiv!(w.F, c.u)
    # ‖p‖² for the unit row gᶠ
    pp = 1.0 - dot(c.c, c.u)
    α = 2 * c.Gv[facet] / pp
    for k in nzrange(Gt, facet)
        c.v[gi[k]] -= α * gv[k]
    end
    mul!(c.v, w.Et, c.u, α, 1.0)
    GG = w.GG
    ri, rv = rowvals(GG), nonzeros(GG)
    for k in nzrange(GG, facet)
        c.Gv[ri[k]] -= α * rv[k]
    end
    mul!(c.Gv, w.GE, c.u, α, 1.0)
    return c
end
