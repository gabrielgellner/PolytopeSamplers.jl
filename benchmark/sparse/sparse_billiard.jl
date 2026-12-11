# Prototype: the billiard walk in the original variables with sparse constraints.
#
#     julia --project=benchmark sparse_billiard.jl S [scaling]
#
# The polytope {M y ≤ q, C y = d} keeps every bound and inequality (no pruning). Directions
# and facet normals are projected onto null(C) by Π a = a - Cᵀ (C Cᵀ)⁻¹ C a; on food webs each
# variable lies in one equality row, so C Cᵀ is diagonal and Π a is sparse. A reflection off
# facet i updates the rates M v with the sparse vector M Π mᵢ, cached per facet. The start is
# the Chebyshev center in the affine hull from one sparse linear program. `scaling` is `none`
# (y = x) or `pilot` (y = x ./ σ, σ the standard deviations of a pilot run).

using PolytopeSamplers
using HiGHS, JuMP
using LinearAlgebra
using SparseArrays
using Random
using Printf

include(joinpath(@__DIR__, "..", "..", "examples", "foodweb_study.jl"))

function food_web(S)
    rng = Xoshiro(2026)
    web = generalized_cascade_network(rng, S, 0.15)
    x = pyramid_biomass(rng, web)
    S <= 60 && return feasible_food_web(rng, web, x).P
    coordinates = FoodWebPolytope(web, x, zeros(S)).coordinates
    index = Dict(c => k for (k, c) in enumerate(coordinates))
    θ = 5 .* rand(rng, length(coordinates))
    for (k, (kind, i, j)) in enumerate(coordinates)
        kind === :gain && (θ[k] = rand(rng) * θ[index[(:loss, j, i)]])
    end
    C = polytope(FoodWebPolytope(x, zeros(S), coordinates)).C
    return polytope(FoodWebPolytope(x, -(C * θ), coordinates))
end

struct SparseBody
    M::SparseMatrixCSC{Float64, Int}   # unit rows
    Mt::SparseMatrixCSC{Float64, Int}  # columns are the facet normals
    q::Vector{Float64}
    C::SparseMatrixCSC{Float64, Int}
    Ct::SparseMatrixCSC{Float64, Int}
    d::Vector{Float64}
    F::Cholesky{Float64, Matrix{Float64}}  # C Cᵀ (S × S)
    scale::Vector{Float64}             # x = scale .* y
    # per facet, built on first use: Π mᵢ, ‖Π mᵢ‖², M Π mᵢ
    p::Vector{Union{Nothing, SparseVector{Float64, Int}}}
    pp::Vector{Float64}
    Mp::Vector{Union{Nothing, SparseVector{Float64, Int}}}
end

function SparseBody(P::Polytope, scale = ones(length(P.lower)))
    n = length(P.lower)
    rows, rhs = SparseMatrixCSC{Float64, Int}[], Float64[]
    up = findall(isfinite, P.upper); lo = findall(isfinite, P.lower)
    push!(rows, sparse(1:length(up), up, ones(length(up)), length(up), n)); append!(rhs, P.upper[up])
    push!(rows, sparse(1:length(lo), lo, -ones(length(lo)), length(lo), n)); append!(rhs, -P.lower[lo])
    push!(rows, sparse(P.A)); append!(rhs, P.b)
    M = reduce(vcat, rows) * Diagonal(scale)
    norms = [norm(M[i, :]) for i in axes(M, 1)]
    M = Diagonal(1 ./ norms) * M
    q = rhs ./ norms
    C = sparse(P.C) * Diagonal(scale)
    F = cholesky(Symmetric(Matrix(C * C')))
    m = size(M, 1)
    return SparseBody(
        M, sparse(M'), q, C, sparse(C'), P.d, F, scale,
        fill(nothing, m), fill(NaN, m), fill(nothing, m)
    )
end

project(B::SparseBody, a::SparseVector) = a - B.Ct * sparsevec(B.F \ Vector(B.C * a))
function project!(B::SparseBody, v::Vector)
    v .-= B.Ct * (B.F \ (B.C * v))
    return v
end

function facet!(B::SparseBody, i)
    if B.p[i] === nothing
        p = project(B, B.Mt[:, i])
        dropzeros!(p)
        B.p[i] = p
        B.pp[i] = dot(p, p)
        B.Mp[i] = B.M * p
    end
    return B.p[i], B.pp[i], B.Mp[i]
end

# The Chebyshev center in the affine hull, in y
function center(B::SparseBody)
    m, n = size(B.M)
    r = [sqrt(facet!(B, i)[2]) for i in 1:m]
    model = JuMP.Model(HiGHS.Optimizer)
    JuMP.set_silent(model)
    y = JuMP.@variable(model, [1:n])
    JuMP.@variable(model, 0 <= t <= 1.0e3)
    JuMP.@constraint(model, B.M * y .+ r .* t .<= B.q)
    JuMP.@constraint(model, B.C * y .== B.d)
    JuMP.@objective(model, Max, t)
    JuMP.optimize!(model)
    return JuMP.value.(y), JuMP.value(t)
end

mutable struct Chain
    const B::SparseBody
    const y::Vector{Float64}
    const v::Vector{Float64}
    const slack::Vector{Float64}
    const rate::Vector{Float64}
    const ystart::Vector{Float64}
    const L::Float64
    # event-driven step: the time each coordinate and slack was last brought up to date, and
    # an indexed min-heap of the rows' hit times
    const ty::Vector{Float64}
    const ts::Vector{Float64}
    const key::Vector{Float64}
    const heap::Vector{Int}
    const pos::Vector{Int}
    reflections::Int
    abandoned::Int
end
function Chain(B, y0, L)
    n, m = length(y0), length(B.q)
    return Chain(
        B, copy(y0), similar(y0), zeros(m), zeros(m), similar(y0), L,
        zeros(n), zeros(m), zeros(m), collect(1:m), collect(1:m), 0, 0
    )
end

const EVENT = get(ENV, "EVENT", "1") == "1"

# ── indexed binary min-heap on c.key ──
@inline function swap!(c, a, b)
    ia, ib = c.heap[a], c.heap[b]
    c.heap[a], c.heap[b] = ib, ia
    c.pos[ib], c.pos[ia] = a, b
    return
end
function sift_up!(c, a)
    while a > 1
        p = a >> 1
        c.key[c.heap[p]] <= c.key[c.heap[a]] && return
        swap!(c, a, p); a = p
    end
    return
end
function sift_down!(c, a)
    m = length(c.heap)
    while true
        l = 2a; l > m && return
        r = l + 1
        b = (r <= m && c.key[c.heap[r]] < c.key[c.heap[l]]) ? r : l
        c.key[c.heap[a]] <= c.key[c.heap[b]] && return
        swap!(c, a, b); a = b
    end
    return
end
function heapify!(c)
    for a in (length(c.heap) >> 1):-1:1
        sift_down!(c, a)
    end
    return
end
function set_key!(c, i, k)
    old = c.key[i]; c.key[i] = k
    k < old ? sift_up!(c, c.pos[i]) : sift_down!(c, c.pos[i])
    return
end
hit_time(t, s, r) = r > 1.0e-12 ? t + max(s, 0.0) / r : Inf

function step!(rng, c::Chain; max_reflections = 100_000)
    EVENT || return step_scan!(rng, c; max_reflections)
    B = c.B
    randn!(rng, c.v)
    project!(B, c.v)
    normalize!(c.v)
    mul!(c.slack, B.M, c.y); c.slack .= B.q .- c.slack
    mul!(c.rate, B.M, c.v)
    copyto!(c.ystart, c.y)
    fill!(c.ty, 0.0); fill!(c.ts, 0.0)
    for i in eachindex(c.key)
        c.key[i] = hit_time(0.0, c.slack[i], c.rate[i])
    end
    heapify!(c)
    T = randexp(rng) * c.L
    for _ in 1:max_reflections
        f = c.heap[1]
        t = c.key[f]
        if T <= t
            @inbounds for j in eachindex(c.y)
                c.y[j] += c.v[j] * (T - c.ty[j])
            end
            return c
        end
        p, pp, Mp = facet!(B, f)
        α = 2 * c.rate[f] / pp
        pi, pv = findnz(p)
        @inbounds for (j, pj) in zip(pi, pv)
            c.y[j] += c.v[j] * (t - c.ty[j]); c.ty[j] = t
            c.v[j] -= α * pj
        end
        c.slack[f] -= c.rate[f] * (t - c.ts[f]); c.ts[f] = t
        c.slack[f] = 0.0
        mi, mv = findnz(Mp)
        @inbounds for (j, mj) in zip(mi, mv)
            c.slack[j] -= c.rate[j] * (t - c.ts[j]); c.ts[j] = t
            c.rate[j] -= α * mj
            set_key!(c, j, hit_time(t, c.slack[j], c.rate[j]))
        end
        c.reflections += 1
    end
    copyto!(c.y, c.ystart)
    c.abandoned += 1
    return c
end

function step_scan!(rng, c::Chain; max_reflections = 100_000)
    B = c.B
    randn!(rng, c.v)
    project!(B, c.v)
    normalize!(c.v)
    mul!(c.slack, B.M, c.y); c.slack .= B.q .- c.slack
    mul!(c.rate, B.M, c.v)
    copyto!(c.ystart, c.y)
    T = randexp(rng) * c.L
    for _ in 1:max_reflections
        λ, f = Inf, 0
        @inbounds for i in eachindex(c.rate)
            if c.rate[i] > 1.0e-12
                l = max(c.slack[i], 0.0) / c.rate[i]
                l < λ && (λ = l; f = i)
            end
        end
        t = min(T, λ)
        c.y .+= t .* c.v
        c.slack .-= t .* c.rate
        T <= λ && return c
        T -= λ
        c.slack[f] = 0.0
        p, pp, Mp = facet!(B, f)
        α = 2 * c.rate[f] / pp
        for (j, pj) in zip(findnz(p)...)
            c.v[j] -= α * pj
        end
        for (j, mj) in zip(findnz(Mp)...)
            c.rate[j] -= α * mj
        end
        c.reflections += 1
    end
    copyto!(c.y, c.ystart)
    c.abandoned += 1
    return c
end

# volesti's burn-in of the trajectory length: the spread of the ends of 10 + log k short walks
function burnin_length(B, y0, L, k)
    rng = Xoshiro(0x6d6d6373)
    for _ in 1:30
        ends = [copy(y0)]
        for _ in 1:(10 + floor(Int, log(k)))
            c = Chain(B, y0, L)
            for _ in 1:10
                step!(rng, c)
            end
            push!(ends, copy(c.y))
        end
        spread = max(maximum(norm(a - b) for a in ends, b in ends), 2 * maximum(e -> norm(e - y0), ends))
        grown = spread > 1.1 * L
        L = max(L, spread)
        grown || break
    end
    return L
end

# `nchains` chains of `N` kept points, every `thin` steps, in x
function run_chains(B, y0, L, N, thin; nchains = 4, seed = 1)
    chains = Matrix{Float64}[]
    refl = 0
    for j in 1:nchains
        rng = Xoshiro(seed + j)
        c = Chain(B, y0, L)
        for _ in 1:(10 * thin)
            step!(rng, c)  # burn-in
        end
        X = Matrix{Float64}(undef, length(y0), N)
        for s in 1:N
            for _ in 1:thin
                step!(rng, c)
            end
            X[:, s] .= B.scale .* c.y
        end
        refl += c.reflections
        push!(chains, X)
    end
    return chains, refl
end

function measure(B, y0, L, k; seconds = 60.0, N = 4000)
    # time one step to choose the thinning that fills `seconds`
    t1 = @elapsed run_chains(B, y0, L, 20, 1; nchains = 1)
    per_step = t1 / 30
    thin = max(1, floor(Int, seconds / (4 * N * per_step)))
    t = @elapsed chains, refl = run_chains(B, y0, L, N, thin)
    d = diagnostics(chains)
    return (;
        ess = d.min_ess, rhat = d.max_rhat, seconds = t, thin, per_step = t / (4 * (N + 10) * thin),
        reflections = refl / (4 * (N + 10) * thin), mean = d.mean, mcse = d.mcse_mean,
    )
end

main(S::Integer, scaling = "none"; kwargs...) = main(food_web(S), scaling; S, kwargs...)

# The polytope in standard form: a slack s = b - A x ≥ 0 per inequality, so every constraint
# is a bound, with the slacks bounded by the widest gap of b - A x over the box
function lifted(P::Polytope)
    m, n = size(P.A)
    Ap, An = max.(P.A, 0), min.(P.A, 0)
    smax = P.b .- (An * P.upper .+ Ap * P.lower)  # b - min A x over the box
    C = [P.C zeros(size(P.C, 1), m); P.A Matrix(1.0I, m, m)]
    return Polytope([P.lower; zeros(m)], [P.upper; smax], zeros(0, n + m), Float64[], C, [P.d; P.b])
end

function main(P::Polytope, scaling = "none"; S = 0, seconds = 60.0, pilots = parse(Int, get(ENV, "PILOTS", "1")))
    n = length(P.lower)
    k = n - size(P.C, 1)
    tb = @elapsed B = SparseBody(P)
    tc = @elapsed (y0, r) = center(B)
    @printf(
        "S = %d, n = %d, k = %d, rows = %d, nnz(M) = %d; setup %.2f s, center %.2f s, r = %.3g\n",
        S, n, k, size(B.M, 1), nnz(B.M), tb, tc, r
    )
    for _ in 1:(scaling == "pilot" ? pilots : 0)
        tl = @elapsed L = burnin_length(B, y0, 2 * sqrt(k) * r, k)
        pilot = measure(B, y0, L, k; seconds = seconds / 4, N = 200)
        X = reduce(hcat, run_chains(B, y0, L, 200, pilot.thin; nchains = 2)[1])
        σ = vec(std(X; dims = 2))
        σ = max.(σ, 1.0e-3 * maximum(σ))
        x0 = B.scale .* y0
        B = SparseBody(P, σ)
        y0, r = center(B)
        @printf("pilot scaling: σ from %.3g to %.3g, pilot %.0f s\n", minimum(σ), maximum(σ), pilot.seconds + tl)
    end
    lf = get(ENV, "LFACTOR", "")
    tl = @elapsed L = isempty(lf) ? burnin_length(B, y0, 2 * sqrt(k) * r, k) : parse(Float64, lf) * 2 * sqrt(k) * r
    @printf("trajectory length %.3g (2√k r = %.3g), burn-in %.1f s\n", L, 2 * sqrt(k) * r, tl)
    res = measure(B, y0, L, k; seconds)
    @printf(
        "min ESS %.0f in %.1f s: %.3g ESS/s, R̂ %.3f, %.3g ms per step, %.1f reflections per step, thin %d\n",
        res.ess, res.seconds, res.ess / res.seconds, res.rhat, 1000 * res.per_step, res.reflections, res.thin
    )
    return res
end

std(X; dims) = sqrt.(sum(abs2, X .- sum(X; dims) ./ size(X, dims); dims) ./ (size(X, dims) - 1))

if abspath(PROGRAM_FILE) == abspath(joinpath(@__DIR__, "sparse_billiard.jl"))
    main(parse(Int, ARGS[1]), get(ARGS, 2, "none"); seconds = parse(Float64, get(ARGS, 3, "60")))
end
