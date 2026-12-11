# Prototype of CRHMC on a SparseWarmup (#228), to decide whether to port it (#180).
#
#     julia --project=benchmark -t 1 benchmark/sparse/crhmc.jl 30 60
#
# In the coordinates `y` of `sparse_warmup`, the polytope is `{y : G y ≤ h, E y = 0}`, and
# the barrier metric `g = Gᵀ S⁻² G` is block diagonal over the variables that share an
# inequality. Following PolytopeSamplerMatlab (code/Hamiltonian.m, code/implicit_midpoint.m,
# commit f85505c, GPL-3.0), the Hamiltonian is
#
#     H(y, v) = ½ (log det g + log det W) + ½ vᵀ Π v,   W = E g⁻¹ Eᵀ,
#     Π = g⁻¹ - g⁻¹ Eᵀ W⁻¹ E g⁻¹,
#
# with momentum `v ~ N(0, g)` in all `n` coordinates. The implicit midpoint rule takes the
# block-diagonal `g` exactly at the midpoint and refines the multiplier `ν` of the
# equalities with the factor of `W` from the start of the step (approxDK). The step ends by
# projecting onto `E y = 0`. Here `W` is a dense `p × p` matrix, with `p` the number of
# equalities, and its inverse gives the leverage scores exactly. The step-size rules are
# those of `src/crhmc.jl`.

using PolytopeSamplers
using PolytopeSamplers: SparseWarmup, coupled_blocks, dimension, start_state, CRHMC_WARMUP,
    CRHMC_MAX_BAD, CRHMC_TARGET_ODE, CRHMC_SHRINK, CRHMC_MIN_STEP, CRHMC_MAX_WARMUP
using LinearAlgebra
using SparseArrays
using Random: Xoshiro, randn!, AbstractRNG
using Printf

struct Block
    idx::Vector{Int}     # variables
    rows::Vector{Int}    # rows of G on these variables
    Gl::Matrix{Float64}  # G[rows, idx]
    eq::Vector{Int}      # rows of E on these variables
    El::Matrix{Float64}  # E[eq, idx]
    ginv::Matrix{Float64}
    L::Matrix{Float64}   # lower Cholesky factor of g
end

struct Geometry
    w::SparseWarmup
    blocks::Vector{Block}
    Gt::SparseMatrixCSC{Float64, Int}
    Et::SparseMatrixCSC{Float64, Int}
end

function Geometry(w::SparseWarmup)
    G, E = w.G, w.E
    n = size(G, 2)
    groups = coupled_blocks(G, n)
    Gc, Ec = sparse(G'), sparse(E')
    blocks = Block[]
    for idx in groups
        sort!(idx)
        rows = sort!(unique(reduce(vcat, [rowvals(G)[nzrange(G, j)] for j in idx]; init = Int[])))
        eq = sort!(unique(reduce(vcat, [rowvals(E)[nzrange(E, j)] for j in idx]; init = Int[])))
        b = length(idx)
        push!(blocks, Block(idx, rows, Matrix(G[rows, idx]), eq, Matrix(E[eq, idx]), zeros(b, b), zeros(b, b)))
    end
    return Geometry(w, blocks, Gc, Ec)
end

mutable struct Chain
    geo::Geometry
    method::CRHMC
    p::Int
    # metric at `metric_y`
    metric_y::Vector{Float64}
    s::Vector{Float64}
    W::Matrix{Float64}
    Winv::Matrix{Float64}
    FW::Cholesky{Float64, Matrix{Float64}} # factor of W at the start of the step
    logdet::Float64
    ok::Bool
    tau::Vector{Float64}
    # state
    y::Vector{Float64}
    v::Vector{Float64}
    dU::Vector{Float64}
    dU_y::Vector{Float64}
    # buffers
    y1::Vector{Float64}; v1::Vector{Float64}; y2::Vector{Float64}; v2::Vector{Float64}
    ymid::Vector{Float64}; vmid::Vector{Float64}; yold::Vector{Float64}
    u::Vector{Float64}; t::Vector{Float64}; r::Vector{Float64}; smid::Vector{Float64}
    nu::Vector{Float64}; c::Vector{Float64}; dKdy::Vector{Float64}
    # step size
    h::Float64; momentum::Float64; accumulated::Float64; effective::Float64
    warmed_up::Bool; consecutive_bad::Int; iter_since::Float64; reject_since::Float64; ode_since::Float64
    proposed::Int; accepted::Int; ode_total::Int; failures::Int
end

function Chain(geo::Geometry, method::CRHMC, y0)
    n = size(geo.w.G, 2); m = size(geo.w.G, 1); p = size(geo.w.E, 1)
    v() = zeros(n)
    h = CRHMC_MIN_STEP
    return Chain(
        geo, method, p, fill(NaN, n), zeros(m), zeros(p, p), zeros(p, p), cholesky(Matrix(1.0I, max(p, 1), max(p, 1))),
        0.0, false, zeros(m), copy(y0), v(), v(), fill(NaN, n),
        v(), v(), v(), v(), v(), v(), v(), v(), v(), zeros(m), zeros(m), zeros(p), zeros(p), v(),
        h, 1 - min(1, h / method.effective_step_size), 0.0, 0.0, false, 0, 0.0, 0.0, 0.0, 0, 0, 0, 0,
    )
end

function slacks!(s, w, y)
    mul!(s, w.G, y)
    ok = true
    @inbounds for i in eachindex(s)
        s[i] = w.h[i] - s[i]
        ok &= s[i] > 0
    end
    return ok
end

# Block factors of g at slacks `s`; returns ½ log det g
function block_metric!(geo::Geometry, s)
    half_logdet = 0.0
    @inbounds for B in geo.blocks
        b = length(B.idx)
        g = B.ginv # build g in ginv, then invert in place
        fill!(g, 0.0)
        if isempty(B.rows)
            for a in 1:b
                g[a, a] = 1.0
            end
        else
            for (r, i) in enumerate(B.rows)
                si2 = 1 / s[i]^2
                for c in 1:b, a in 1:b
                    g[a, c] += B.Gl[r, a] * B.Gl[r, c] * si2
                end
            end
        end
        if b == 1
            B.L[1, 1] = sqrt(g[1, 1])
            half_logdet += log(B.L[1, 1])
            g[1, 1] = 1 / g[1, 1]
        elseif b == 2
            l11 = sqrt(g[1, 1]); l21 = g[2, 1] / l11; l22 = sqrt(g[2, 2] - l21^2)
            B.L[1, 1] = l11; B.L[2, 1] = l21; B.L[2, 2] = l22; B.L[1, 2] = 0.0
            half_logdet += log(l11) + log(l22)
            d = g[1, 1] * g[2, 2] - g[1, 2]^2
            a11 = g[2, 2] / d; a12 = -g[1, 2] / d; a22 = g[1, 1] / d
            g[1, 1] = a11; g[1, 2] = a12; g[2, 1] = a12; g[2, 2] = a22
        else
            C = cholesky(Symmetric(g))
            B.L .= C.L
            half_logdet += logdet(C) / 2
            g .= inv(C)
        end
    end
    return half_logdet
end

# out = g⁻¹ x, blockwise, at the current block factors
function ginv!(out, geo::Geometry, x)
    @inbounds for B in geo.blocks
        b = length(B.idx)
        for a in 1:b
            acc = 0.0
            for c in 1:b
                acc += B.ginv[a, c] * x[B.idx[c]]
            end
            out[B.idx[a]] = acc
        end
    end
    return out
end

# The metric, W, its inverse and the leverage-score terms τ at y
function metric!(ch::Chain, y)
    y == ch.metric_y && return ch.ok
    copyto!(ch.metric_y, y)
    geo = ch.geo
    ch.ok = slacks!(ch.s, geo.w, y)
    ch.ok || return false
    ld = block_metric!(geo, ch.s)
    p = ch.p
    if p > 0
        W = ch.W
        fill!(W, 0.0)
        @inbounds for B in geo.blocks
            isempty(B.eq) && continue
            b = length(B.idx)
            for (ja, a) in enumerate(B.eq), (jc, c) in enumerate(B.eq)
                acc = 0.0
                for k in 1:b, l in 1:b
                    acc += B.El[ja, k] * B.ginv[k, l] * B.El[jc, l]
                end
                W[a, c] += acc
            end
        end
        F = cholesky(Symmetric(W); check = false)
        issuccess(F) || (ch.ok = false; return false)
        ch.FW = F
        ld += logdet(F) / 2
        ch.Winv .= inv(F)
    end
    ch.logdet = ld
    # τᵢ = gᵢᵀ Π gᵢ
    tau = ch.tau
    @inbounds for B in geo.blocks
        b = length(B.idx)
        ne = length(B.eq)
        for (r, i) in enumerate(B.rows)
            # t = ginv gᵢ (local), q = El t
            acc = 0.0
            tv = zeros(b) # small allocation, prototype
            for a in 1:b
                x = 0.0
                for c in 1:b
                    x += B.ginv[a, c] * B.Gl[r, c]
                end
                tv[a] = x
                acc += B.Gl[r, a] * x
            end
            if ne > 0
                qv = B.El * tv
                for (ja, a) in enumerate(B.eq), (jc, c) in enumerate(B.eq)
                    acc -= qv[ja] * ch.Winv[a, c] * qv[jc]
                end
            end
            tau[i] = acc
        end
    end
    return true
end

function grad_potential!(out, ch::Chain, y)
    metric!(ch, y) || return false
    @inbounds for i in eachindex(ch.r)
        ch.r[i] = ch.tau[i] / ch.s[i]^3
    end
    mul!(out, ch.geo.Gt, ch.r)
    return true
end

# ½ vᵀ Π v with Π at the current metric
function kinetic(ch::Chain, v)
    geo = ch.geo
    ginv!(ch.u, geo, v)
    K = dot(v, ch.u)
    if ch.p > 0
        mul!(ch.c, geo.w.E, ch.u)
        K -= dot(ch.c, ch.Winv, ch.c)
    end
    return K / 2
end

hamiltonian(ch, y, v) = metric!(ch, y) ? ch.logdet + kinetic(ch, v) : Inf

# Project y onto E y = 0 in the metric at y: y ← y - g⁻¹ Eᵀ W⁻¹ E y
function project!(ch::Chain, y)
    ch.p == 0 && return y
    metric!(ch, y) || return y
    mul!(ch.c, ch.geo.w.E, y)
    ch.c .= ch.Winv * ch.c
    mul!(ch.t, ch.geo.Et, ch.c)
    ginv!(ch.u, ch.geo, ch.t)
    y .-= ch.u
    return y
end

# PolytopeSamplerMatlab's implicit_midpoint.m with approxDK; returns iterations, 0 on failure
function implicit_midpoint!(ch::Chain, h)
    geo = ch.geo
    if ch.y != ch.dU_y
        grad_potential!(ch.dU, ch, ch.y) || return 0
        copyto!(ch.dU_y, ch.y)
    end
    metric!(ch, ch.y) || return 0
    F = ch.FW # the factor of W at the start of the step
    copyto!(ch.y1, ch.y)
    @. ch.v1 = ch.v - (h / 2) * ch.dU
    copyto!(ch.y2, ch.y1); copyto!(ch.v2, ch.v1)
    fill!(ch.nu, 0.0)
    tol = ch.method.implicit_tol
    for iteration in 1:ch.method.max_ode_steps
        @. ch.ymid = (ch.y1 + ch.y2) / 2
        @. ch.vmid = (ch.v1 + ch.v2) / 2
        slacks!(ch.smid, geo.w, ch.ymid) || return 0
        block_metric!(geo, ch.smid) # g exactly at the midpoint
        # u = g⁻¹ (v - Eᵀ ν); ν += W⁻¹ E u; u = g⁻¹ (v - Eᵀ ν)
        if ch.p > 0
            mul!(ch.t, geo.Et, ch.nu)
            @. ch.t = ch.vmid - ch.t
            ginv!(ch.u, geo, ch.t)
            mul!(ch.c, geo.w.E, ch.u)
            ldiv!(F, ch.c)
            ch.nu .+= ch.c
            mul!(ch.t, geo.Et, ch.nu)
            @. ch.t = ch.vmid - ch.t
            ginv!(ch.u, geo, ch.t)
        else
            ginv!(ch.u, geo, ch.vmid)
        end
        # dK/dy = -Gᵀ ((G u)² ./ s³)
        mul!(ch.r, geo.w.G, ch.u)
        @inbounds for i in eachindex(ch.r)
            ch.r[i] = -ch.r[i]^2 / ch.smid[i]^3
        end
        mul!(ch.dKdy, geo.Gt, ch.r)
        @. ch.yold = ch.y2
        @. ch.y2 = ch.y1 + h * ch.u
        @. ch.v2 = ch.v1 - h * ch.dKdy
        @. ch.yold = ch.y2 - ch.yold
        mul!(ch.r, geo.w.G, ch.yold)
        dist = 0.0
        @inbounds for i in eachindex(ch.r)
            dist += (ch.r[i] / ch.smid[i])^2
        end
        dist /= h
        # the block metric must be restored at the start point if metric! is cached there
        if dist < tol
            ch.metric_y[1] = NaN # block factors were overwritten
            grad_potential!(ch.dU, ch, ch.y2) || return 0
            @. ch.v2 -= (h / 2) * ch.dU
            project!(ch, ch.y2)
            copyto!(ch.dU_y, ch.y2)
            # dU at the projected point: recompute (the projection moves y by rounding error)
            grad_potential!(ch.dU, ch, ch.y2) || return 0
            return iteration
        end
        (isfinite(dist) && dist < 1.0e16) || (ch.metric_y[1] = NaN; return 0)
    end
    ch.metric_y[1] = NaN
    return 0
end

function refresh!(rng, ch::Chain, μ)
    metric!(ch, ch.y)
    randn!(rng, ch.t)
    @inbounds for B in ch.geo.blocks
        b = length(B.idx)
        for a in b:-1:1
            acc = 0.0
            for c in 1:a
                acc += B.L[a, c] * ch.t[B.idx[c]]
            end
            ch.u[B.idx[a]] = acc
        end
    end
    @. ch.v = sqrt(μ) * ch.v + sqrt(1 - μ) * ch.u
    return ch.v
end

function hmc_step!(rng, ch::Chain)
    h = ch.h
    refresh!(rng, ch, ch.momentum)
    H1 = hamiltonian(ch, ch.y, ch.v)
    dU_old = copy(ch.dU); dU_y_old = copy(ch.dU_y)
    iterations = implicit_midpoint!(ch, h)
    prob = 0.0
    if iterations > 0
        H2 = hamiltonian(ch, ch.y2, ch.v2)
        prob = isfinite(H2) ? min(1.0, exp(H1 - H2)) : 0.0
    else
        ch.failures += 1
    end
    ch.proposed += 1
    ch.ode_total += iterations
    accept = rand(rng) < prob
    if accept
        copyto!(ch.y, ch.y2); copyto!(ch.v, ch.v2)
        ch.accepted += 1
    else
        ch.v .*= -1
        copyto!(ch.dU, dU_old); copyto!(ch.dU_y, dU_y_old)
    end
    ch.accumulated = prob * ch.momentum * ch.accumulated + h
    accept && (ch.effective += h * ch.accumulated)
    adapt!(ch, prob, iterations == 0 ? ch.method.max_ode_steps : iterations)
    return ch
end

function adapt!(c::Chain, prob, iterations)
    method = c.method
    bad = prob < 0.5 || iterations >= method.max_ode_steps
    c.consecutive_bad = bad ? c.consecutive_bad + 1 : 0
    ratio = c.effective / CRHMC_WARMUP
    if ratio < 1 && !c.warmed_up && c.consecutive_bad < CRHMC_MAX_BAD
        c.h = method.initial_step_size * min(ratio + 0.01, 1.0)
        c.momentum = 1 - min(1.0, c.h / method.effective_step_size)
        return
    end
    c.warmed_up = true
    c.iter_since += 1
    c.reject_since += 1 - prob
    c.ode_since += iterations
    shifted = c.iter_since + 20 / (1 - c.momentum)
    target = (1 - c.momentum)^(2 / 3) / 4
    if c.reject_since > target * shifted || c.consecutive_bad > CRHMC_MAX_BAD ||
            c.ode_since > CRHMC_TARGET_ODE * shifted
        c.iter_since = 0.0; c.reject_since = 0.0; c.ode_since = 0.0; c.consecutive_bad = 0
        c.h = max(c.h / CRHMC_SHRINK, CRHMC_MIN_STEP)
        c.momentum = 1 - min(0.999, c.h / method.effective_step_size)
    end
    c.iter_since += 1
    return
end

# Run one chain: warm up, then N steps keeping every `thin`-th x
function run_chain(rng, geo::Geometry, N; thin = 1, method = CRHMC())
    w = geo.w
    y0 = start_state(BilliardWalk(), w, rng).z
    ch = Chain(geo, method, y0)
    metric!(ch, ch.y) || error("start outside")
    refresh!(rng, ch, 0.0)
    steps = 0
    while !ch.warmed_up && steps < CRHMC_MAX_WARMUP
        hmc_step!(rng, ch); steps += 1
    end
    ch.proposed = 0; ch.accepted = 0; ch.ode_total = 0; ch.failures = 0
    X = zeros(size(w.G, 2), N)
    x = similar(w.center)
    for j in 1:N
        for _ in 1:thin
            hmc_step!(rng, ch)
        end
        mul!(x, w.R, ch.y); x .+= w.center
        X[:, j] .= x
    end
    return X, ch, steps
end

include(joinpath(@__DIR__, "..", "sparse.jl")) # thin_food_web

const BUDGET = parse(Float64, get(ENV, "BENCH_MAX_SECONDS", "300")) # of sampling, per web

function measure_crhmc(S; nchains = 4)
    P = thin_food_web(S)
    tw = @elapsed w = sparse_warmup(P)
    geo = Geometry(w)
    k = dimension(w)
    # pilot: time per step after warm-up
    tp = @elapsed (Xp, chp, wsteps) = run_chain(Xoshiro(100), geo, 50)
    tpilot = @elapsed run_chain(Xoshiro(101), geo, 0) # warm-up alone
    per_step = max(tp - tpilot, 1.0e-6) / 50
    N = clamp(round(Int, BUDGET / (nchains * per_step)), 200, 20_000)
    thin = max(1, N ÷ 2000)
    Nk = N ÷ thin
    X = Matrix{Float64}[]
    stats = []
    ts = @elapsed for j in 1:nchains
        Xj, ch, ws = run_chain(Xoshiro(j), geo, Nk; thin)
        push!(X, Xj)
        push!(stats, (ch.accepted / ch.proposed, ch.ode_total / ch.proposed, ch.failures / ch.proposed, ch.h, ws))
    end
    d = diagnostics(X)
    steps = nchains * Nk * thin
    acc = sum(s[1] for s in stats) / nchains
    ode = sum(s[2] for s in stats) / nchains
    fail = sum(s[3] for s in stats) / nchains
    hs = round.([s[4] for s in stats]; sigdigits = 2)
    ws = [s[5] for s in stats]
    @printf(
        "| %d | %d | %.2g s | %.3g ms | %.0f | %.3g | %.3g | %.2f | %.1f | %.3f | %s | %s |\n",
        S, k, tw, 1000 * ts / steps, steps / d.min_ess, d.min_ess / ts, d.max_rhat, acc, ode, fail, hs, ws,
    )
    flush(stdout)
    return X, w
end

if abspath(PROGRAM_FILE) == @__FILE__
    BLAS.set_num_threads(1)
    measure_crhmc(15) # compile
    println("| S | k | sparse_warmup | time per step | steps per ESS | ESS/s | R̂ | acceptance | implicit iterations | failed | final h | warm-up steps |")
    println("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for S in (isempty(ARGS) ? [30, 60, 100, 200] : parse.(Int, ARGS))
        measure_crhmc(S)
    end
end
