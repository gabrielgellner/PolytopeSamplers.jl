# CRHMC on a SparseWarmup: the integrator of `crhmc.jl` in the coordinates `y` (`z` in the
# state) of all variables, with the equalities `E y = 0` held by the Hamiltonian, as
# PolytopeSamplerMatlab does in the original variables (code/Hamiltonian.m, commit f85505c,
# GPL-3.0; Kook, Lee, Shen & Vempala). The barrier metric `g = Gᵀ S⁻² G` is block diagonal
# over the variables that share an inequality, the blocks of `sparse_warmup`, so its factor
# and inverse cost `O(Σ b³)` for blocks of `b` variables. With `W = E g⁻¹ Eᵀ`, one row per
# equality, and `Π = g⁻¹ - g⁻¹ Eᵀ W⁻¹ E g⁻¹`,
#
#     H(y, v) = ½ (log det g + log det W) + ½ vᵀ Π v,
#
# with momentum `v ~ N(0, g)` in all `n` coordinates. Its gradient in `y` needs the leverage
# scores `τᵢ = gᵢᵀ Π gᵢ` of the rows of `G`, whose `W⁻¹` terms involve only the equalities
# on the block of row `i`. `W` is a dense `p × p` matrix: on food webs `p` is the number of
# species, and its factor and inverse took 1 ms at 200 species (#228). A sparse factor for
# thousands of equalities is #230.

# The blocks of a SparseWarmup, flattened: block `k` has the variables
# `vars[vstart[k]:vstart[k+1]-1]`, the rows `rows[rstart[k]:…]` of `G` on them, whose values
# are the column-major `|rows| × b` matrix at `Gl[goff[k]+1:…]`, the rows `eqs[estart[k]:…]`
# of `E` on them, with values `El[eoff[k]+1:…]`, and `b × b` matrices at offset `moff[k]` of
# the metric arrays of the state
struct BlockLayout
    vstart::Vector{Int}
    vars::Vector{Int}
    rstart::Vector{Int}
    rows::Vector{Int}
    estart::Vector{Int}
    eqs::Vector{Int}
    goff::Vector{Int}
    Gl::Vector{Float64}
    eoff::Vector{Int}
    El::Vector{Float64}
    moff::Vector{Int}
    maxb::Int
    maxeq::Int
end

function BlockLayout(w::SparseWarmup)
    G, E = w.G, w.E
    m, n = size(G)
    p = size(E, 1)
    blocks = coupled_blocks(G, n)
    foreach(sort!, blocks)
    sort!(blocks; by = first)
    vstart, vars = [1], Int[]
    rstart, rows = [1], Int[]
    estart, eqs = [1], Int[]
    goff, Gl, eoff, El, moff = Int[], Float64[], Int[], Float64[], Int[]
    rpos, epos = zeros(Int, m), zeros(Int, p) # local index of a row in the current block
    nm = 0
    for idx in blocks
        b = length(idx)
        append!(vars, idx)
        push!(vstart, length(vars) + 1)
        r0, e0 = length(rows), length(eqs)
        for j in idx
            for l in nzrange(G, j)
                r = rowvals(G)[l]
                rpos[r] > r0 || (push!(rows, r); rpos[r] = length(rows))
            end
            for l in nzrange(E, j)
                r = rowvals(E)[l]
                epos[r] > e0 || (push!(eqs, r); epos[r] = length(eqs))
            end
        end
        nr, ne = length(rows) - r0, length(eqs) - e0
        push!(rstart, length(rows) + 1)
        push!(estart, length(eqs) + 1)
        push!(goff, length(Gl))
        push!(eoff, length(El))
        push!(moff, nm)
        nm += b^2
        Gb, Eb = zeros(nr, b), zeros(ne, b)
        for (a, j) in enumerate(idx)
            for l in nzrange(G, j)
                Gb[rpos[rowvals(G)[l]] - r0, a] = nonzeros(G)[l]
            end
            for l in nzrange(E, j)
                Eb[epos[rowvals(E)[l]] - e0, a] = nonzeros(E)[l]
            end
        end
        append!(Gl, vec(Gb))
        append!(El, vec(Eb))
    end
    maxb = maximum(length, blocks; init = 0)
    maxeq = maximum(k -> estart[k + 1] - estart[k], eachindex(blocks); init = 0)
    return BlockLayout(vstart, vars, rstart, rows, estart, eqs, goff, Gl, eoff, El, moff, maxb, maxeq)
end

nblocks(l::BlockLayout) = length(l.vstart) - 1
metric_length(l::BlockLayout) = isempty(l.moff) ? 0 : last(l.moff) + (l.vstart[end] - l.vstart[end - 1])^2

mutable struct SparseCRHMCState <: AbstractCRHMCState
    const method::CRHMC
    const warmup::SparseWarmup
    const density::Nothing
    const layout::BlockLayout
    const z::Vector{Float64} # y
    const x::Vector{Float64}
    const p::Vector{Float64} # momentum
    # integrator, as in CRHMCState
    const z1::Vector{Float64}
    const p1::Vector{Float64}
    const z2::Vector{Float64}
    const p2::Vector{Float64}
    const zmid::Vector{Float64}
    const pmid::Vector{Float64}
    const zold::Vector{Float64}
    const dKdz::Vector{Float64}
    const dU::Vector{Float64}
    const dU_z::Vector{Float64}
    const dU0::Vector{Float64}
    const dU0_z::Vector{Float64}
    const w::Vector{Float64} # Π(ymid) pmid
    const smid::Vector{Float64}
    const Gd::Vector{Float64}
    const s::Vector{Float64}
    # metric at `metric_z`: block factors `L` and inverses `ginv` of g, the factor `Wf`
    # (upper) of W, and `Winv` (upper triangle) when `winv_ok`
    const metric_z::Vector{Float64}
    const ginv::Vector{Float64}
    const L::Vector{Float64}
    const Wf::Matrix{Float64}
    const Winv::Matrix{Float64}
    # the block inverses at the midpoint
    const ginv_mid::Vector{Float64}
    const L_mid::Vector{Float64}
    # work
    const c::Vector{Float64} # length p
    const nu::Vector{Float64} # multiplier of the equalities, refined over the iterations
    const t::Vector{Float64} # length n
    const u::Vector{Float64} # length n
    const Gw::Vector{Float64} # length m
    const tb::Vector{Float64} # length of the largest block
    const q::Vector{Float64} # largest number of equalities on a block
    half_logdet::Float64
    metric_ok::Bool
    winv_ok::Bool
    logp::Float64
    logp_dU::Float64
    logp_dU0::Float64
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
    stuck::Bool
    warned::Bool
    proposed::Int
    accepted::Int
    last_accepted::Bool
    last_step_size::Float64
end

function chain_state(method::CRHMC, w::SparseWarmup)
    layout = BlockLayout(w)
    m, n = size(w.G)
    p = size(w.E, 1)
    nm = metric_length(layout)
    v() = zeros(n)
    h = CRHMC_MIN_STEP
    return SparseCRHMCState(
        method, w, nothing, layout,
        v(), copy(w.center), v(), # z, x, p
        v(), v(), v(), v(), v(), v(), v(), v(), # z1, p1, z2, p2, zmid, pmid, zold, dKdz
        v(), fill(NaN, n), v(), fill(NaN, n), # dU, dU_z, dU0, dU0_z
        v(), zeros(m), zeros(m), zeros(m), # w, smid, Gd, s
        fill(NaN, n), zeros(nm), zeros(nm), zeros(p, p), zeros(p, p), zeros(nm), zeros(nm),
        zeros(p), zeros(p), v(), v(), zeros(m), zeros(layout.maxb), zeros(layout.maxeq),
        0.0, false, false, 0.0, 0.0, 0.0,
        h, 1 - min(1, h / method.effective_step_size), 0.0, 0.0, false,
        0, 0.0, 0.0, 0.0, false, false, false, 0, 0, false, NaN,
    )
end

constraints(c::SparseCRHMCState) = (c.warmup.G, c.warmup.h)

update_x!(c::SparseCRHMCState) = (sparse_point!(c.x, c.warmup, c.z); c)

# The factors `L` and inverses `ginv` of the blocks of `g = Gᵀ S⁻² G` at slacks `s`, by
# Cholesky factorization in place; ½ log det g, or NaN when a block is not positive definite.
# A block with no rows (fixed variables, which the equalities hold) has metric 1.
function block_metric!(ginv, L, l::BlockLayout, s)
    half_logdet = 0.0
    @inbounds for k in 1:nblocks(l)
        b = l.vstart[k + 1] - l.vstart[k]
        o = l.moff[k]
        nr = l.rstart[k + 1] - l.rstart[k]
        g0 = l.goff[k]
        # g into L (lower triangle, column-major b × b)
        for cidx in 1:b, a in cidx:b
            acc = a == cidx ? (nr == 0 ? 1.0 : CRHMC_RIDGE) : 0.0
            for r in 1:nr
                si = s[l.rows[l.rstart[k] + r - 1]]
                acc += l.Gl[g0 + (a - 1) * nr + r] * l.Gl[g0 + (cidx - 1) * nr + r] / si^2
            end
            L[o + (cidx - 1) * b + a] = acc
        end
        # Cholesky: L lower with g = L Lᵀ
        for j in 1:b
            d = L[o + (j - 1) * b + j]
            for q in 1:(j - 1)
                d -= L[o + (q - 1) * b + j]^2
            end
            d > 0 || return NaN
            d = sqrt(d)
            L[o + (j - 1) * b + j] = d
            half_logdet += log(d)
            for a in (j + 1):b
                v = L[o + (j - 1) * b + a]
                for q in 1:(j - 1)
                    v -= L[o + (q - 1) * b + a] * L[o + (q - 1) * b + j]
                end
                L[o + (j - 1) * b + a] = v / d
            end
            for a in 1:(j - 1)
                L[o + (j - 1) * b + a] = 0.0 # upper triangle
            end
        end
        # ginv = L⁻ᵀ L⁻¹, column by column: solve L Lᵀ x = e_j
        for j in 1:b
            for a in 1:b
                x = a == j ? 1.0 : 0.0
                for q in 1:(a - 1)
                    x -= L[o + (q - 1) * b + a] * ginv[o + (j - 1) * b + q]
                end
                ginv[o + (j - 1) * b + a] = x / L[o + (a - 1) * b + a]
            end
            for a in b:-1:1
                x = ginv[o + (j - 1) * b + a]
                for q in (a + 1):b
                    x -= L[o + (a - 1) * b + q] * ginv[o + (j - 1) * b + q]
                end
                ginv[o + (j - 1) * b + a] = x / L[o + (a - 1) * b + a]
            end
        end
    end
    return half_logdet
end

# out = g⁻¹ x with the block inverses `ginv`
function block_solve!(out, ginv, l::BlockLayout, x)
    @inbounds for k in 1:nblocks(l)
        v0 = l.vstart[k] - 1
        b = l.vstart[k + 1] - l.vstart[k]
        o = l.moff[k]
        for a in 1:b
            acc = 0.0
            for q in 1:b
                acc += ginv[o + (q - 1) * b + a] * x[l.vars[v0 + q]]
            end
            out[l.vars[v0 + a]] = acc
        end
    end
    return out
end

# W = E g⁻¹ Eᵀ into the upper triangle of `W`
function equality_metric!(W, ginv, l::BlockLayout)
    fill!(W, 0.0)
    @inbounds for k in 1:nblocks(l)
        b = l.vstart[k + 1] - l.vstart[k]
        ne = l.estart[k + 1] - l.estart[k]
        o, e0 = l.moff[k], l.eoff[k]
        for jc in 1:ne, ja in 1:ne
            a, c = l.eqs[l.estart[k] + ja - 1], l.eqs[l.estart[k] + jc - 1]
            a <= c || continue
            acc = 0.0
            for q in 1:b, r in 1:b
                acc += l.El[e0 + (r - 1) * ne + ja] * ginv[o + (q - 1) * b + r] * l.El[e0 + (q - 1) * ne + jc]
            end
            W[a, c] += acc
        end
    end
    return W
end

# The metric at `z`: slacks, block factors, and the factor of W; false outside the polytope
# or when a factorization fails
function metric!(c::SparseCRHMCState, z)
    z == c.metric_z && return c.metric_ok
    copyto!(c.metric_z, z)
    w = c.warmup
    c.winv_ok = false
    c.metric_ok = false
    slacks!(c.s, w.G, w.h, z) || return false
    half_logdet = block_metric!(c.ginv, c.L, c.layout, c.s)
    isfinite(half_logdet) || return false
    if !isempty(c.Wf)
        equality_metric!(c.Wf, c.ginv, c.layout)
        _, info = LAPACK.potrf!('U', c.Wf)
        info == 0 || return false
        for i in axes(c.Wf, 1)
            half_logdet += log(c.Wf[i, i])
        end
    end
    c.half_logdet = half_logdet
    c.metric_ok = true
    return true
end

# Solve W x = b in place with the factor at the current metric
solve_equality!(c::SparseCRHMCState, b) = (isempty(b) || LAPACK.potrs!('U', c.Wf, b); b)

# ∇U = Σᵢ (τᵢ / sᵢ³) gᵢ with the leverage scores τᵢ = gᵢᵀ Π gᵢ of the rows of G
function grad_potential!(out, c::SparseCRHMCState, z)
    metric!(c, z) || return false
    l, Winv = c.layout, c.Winv
    if !c.winv_ok && !isempty(Winv)
        copyto!(Winv, c.Wf)
        LAPACK.potri!('U', Winv) # the factor is nonsingular, as potrf! succeeded
        c.winv_ok = true
    end
    @inbounds for k in 1:nblocks(l)
        b = l.vstart[k + 1] - l.vstart[k]
        nr = l.rstart[k + 1] - l.rstart[k]
        ne = l.estart[k + 1] - l.estart[k]
        o, g0, e0 = l.moff[k], l.goff[k], l.eoff[k]
        for r in 1:nr
            # tb = g⁻¹ gᵢ on the block, τ = gᵢᵀ tb - qᵀ W⁻¹ q with q = E tb
            τ = 0.0
            for a in 1:b
                acc = 0.0
                for q in 1:b
                    acc += c.ginv[o + (q - 1) * b + a] * l.Gl[g0 + (q - 1) * nr + r]
                end
                c.tb[a] = acc
                τ += l.Gl[g0 + (a - 1) * nr + r] * acc
            end
            for ja in 1:ne
                acc = 0.0
                for a in 1:b
                    acc += l.El[e0 + (a - 1) * ne + ja] * c.tb[a]
                end
                c.q[ja] = acc
            end
            for jc in 1:ne, ja in 1:ne
                a, e = l.eqs[l.estart[k] + ja - 1], l.eqs[l.estart[k] + jc - 1]
                τ -= c.q[ja] * (a <= e ? Winv[a, e] : Winv[e, a]) * c.q[jc]
            end
            i = l.rows[l.rstart[k] + r - 1]
            c.Gw[i] = τ / c.s[i]^3
        end
    end
    mul!(out, c.warmup.G', c.Gw)
    c.logp_dU = 0.0
    return true
end

# H(y, v) = ½ log det g + ½ log det W + ½ vᵀ Π v; Inf outside the polytope
function hamiltonian(c::SparseCRHMCState, z, p, logp = 0.0)
    metric!(c, z) || return Inf
    block_solve!(c.u, c.ginv, c.layout, p)
    K = dot(p, c.u)
    if !isempty(c.c)
        mul!(c.c, c.warmup.E, c.u)
        copyto!(c.nu, c.c)
        solve_equality!(c, c.nu)
        K -= dot(c.c, c.nu)
    end
    return c.half_logdet + K / 2 - logp
end

# Draw p ← √μ p + √(1 - μ) L ξ, whose fresh part has covariance g
function refresh_momentum!(rng, c::SparseCRHMCState, μ)
    metric!(c, c.z)
    randn!(rng, c.t)
    l = c.layout
    @inbounds for k in 1:nblocks(l)
        v0 = l.vstart[k] - 1
        b = l.vstart[k + 1] - l.vstart[k]
        o = l.moff[k]
        for a in 1:b
            acc = 0.0
            for q in 1:a
                acc += c.L[o + (q - 1) * b + a] * c.t[l.vars[v0 + q]]
            end
            c.u[l.vars[v0 + a]] = acc
        end
    end
    for i in eachindex(c.p)
        c.p[i] = sqrt(μ) * c.p[i] + sqrt(1 - μ) * c.u[i]
    end
    return c.p
end

# Adapted from the approxDK method of PolytopeSamplerMatlab's code/Hamiltonian.m (commit
# f85505c, GPL-3.0): `c.w = g⁻¹ (pmid - Eᵀ ν)` with `g` taken exactly at the midpoint, and
# the multiplier `ν` refined once per iteration with the factor of W from the start of the
# step, so that `E c.w → 0` as the iteration converges
function midpoint_velocity!(c::SparseCRHMCState, iteration)
    w = c.warmup
    slacks!(c.smid, w.G, w.h, c.zmid) || return false
    isfinite(block_metric!(c.ginv_mid, c.L_mid, c.layout, c.smid)) || return false
    if isempty(c.nu)
        block_solve!(c.w, c.ginv_mid, c.layout, c.pmid)
        return true
    end
    iteration == 1 && fill!(c.nu, 0.0)
    for pass in 1:2
        mul!(c.t, w.Et, c.nu)
        for i in eachindex(c.t)
            c.t[i] = c.pmid[i] - c.t[i]
        end
        block_solve!(c.w, c.ginv_mid, c.layout, c.t)
        pass == 2 && break
        mul!(c.c, w.E, c.w)
        solve_equality!(c, c.c)
        for i in eachindex(c.nu)
            c.nu[i] += c.c[i]
        end
    end
    return true
end

# Project onto `E y = 0` in the metric at `z`: `z ← z - g⁻¹ Eᵀ W⁻¹ E z`, as the reference
# does at the end of each step (implicit_midpoint.m, Step 4)
function project!(c::SparseCRHMCState, z)
    isempty(c.c) && return z
    metric!(c, z) || return z
    mul!(c.c, c.warmup.E, z)
    solve_equality!(c, c.c)
    mul!(c.t, c.warmup.Et, c.c)
    block_solve!(c.u, c.ginv, c.layout, c.t)
    for i in eachindex(z)
        z[i] -= c.u[i]
    end
    return z
end
