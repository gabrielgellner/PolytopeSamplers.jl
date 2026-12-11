# Prototype 2: the billiard walk in the original variables, rounded by a sparse matrix.
#
# x = R y with R = H^{-1/2} computed block by block, H = Mᵀ diag(1/τ²) M for the unit
# constraint rows M and a scale τᵢ per row: its slack at the Chebyshev center at first, then
# the standard deviation of its slack in a pilot run. This is the diagonal scaling of the
# standard form (a slack per inequality) written in the original variables. On food webs
# each inequality couples one (gain, loss) pair, so H and R are block diagonal with blocks
# of at most 2. Directions live in null(C R); the projection uses the S × S matrix
# (C R)(C R)ᵀ, so a reflection costs O(n + m + nnz) with no k × k matrix.

include(joinpath(@__DIR__, "thin_webs.jl"))

struct RoundedBody
    R::SparseMatrixCSC{Float64, Int}
    MR::SparseMatrixCSC{Float64, Int}   # unit rows
    MRt::SparseMatrixCSC{Float64, Int}
    q::Vector{Float64}
    CR::SparseMatrixCSC{Float64, Int}   # S × n, columns give C R a for sparse a
    CRt::SparseMatrixCSC{Float64, Int}  # n × S
    F::Cholesky{Float64, Matrix{Float64}}
    Q::SparseMatrixCSC{Float64, Int}    # MR (CR)ᵀ, m × S
    d::Vector{Float64}
    Ma::Vector{Union{Nothing, SparseVector{Float64, Int}}}  # MR aᵢ per facet, on first use
    aa::Vector{Float64}
end

function constraint_rows(P::Polytope)
    n = length(P.lower)
    up = findall(isfinite, P.upper); lo = findall(isfinite, P.lower)
    M = [
        sparse(1:length(up), up, ones(length(up)), length(up), n);
        sparse(1:length(lo), lo, -ones(length(lo)), length(lo), n); sparse(P.A)
    ]
    q = [P.upper[up]; -P.lower[lo]; P.b]
    norms = [norm(M[i, :]) for i in axes(M, 1)]
    return Diagonal(1 ./ norms) * M, q ./ norms
end

# H^{-1/2} for H = Mᵀ diag(w) M, block by block over the connected components of H's pattern
function inverse_sqrt(H::SparseMatrixCSC; power = -0.5)
    n = size(H, 1)
    parent = collect(1:n)
    find(i) = (
        while parent[i] != i
            parent[i] = parent[parent[i]]; i = parent[i]
        end; i
    )
    rows, cols, _ = findnz(H)
    for (i, j) in zip(rows, cols)
        a, b = find(i), find(j); a != b && (parent[a] = b)
    end
    groups = Dict{Int, Vector{Int}}()
    for i in 1:n
        push!(get!(groups, find(i), Int[]), i)
    end
    I_, J_, V_ = Int[], Int[], Float64[]
    for idx in values(groups)
        length(idx) > 500 && error("block of size $(length(idx))")
        E = eigen(Symmetric(Matrix(H[idx, idx])))
        B = E.vectors * Diagonal(E.values .^ power) * E.vectors'
        for (a, i) in enumerate(idx), (b, j) in enumerate(idx)
            push!(I_, i); push!(J_, j); push!(V_, B[a, b])
        end
    end
    return sparse(I_, J_, V_, n, n)
end

function RoundedBody(P::Polytope, τ)
    M, q = constraint_rows(P)
    H = sparse(M' * Diagonal(1 ./ τ .^ 2) * M)
    R = inverse_sqrt(H)
    MR = M * R
    norms = [norm(MR[i, :]) for i in axes(MR, 1)]
    MR = Diagonal(1 ./ norms) * MR
    q = q ./ norms
    CR = sparse(P.C) * R
    F = cholesky(Symmetric(Matrix(CR * CR')))
    Q = MR * CR'
    m = size(MR, 1)
    MRt = sparse(MR')
    aa = [sum(abs2, nonzeros(MRt[:, i])) for i in 1:m]
    return RoundedBody(R, MR, MRt, q, CR, sparse(CR'), F, Q, P.d, fill(nothing, m), aa)
end

# ‖Π aᵢ‖² for every row: ‖a‖² - (C R a)ᵀ F⁻¹ (C R a)
function projected_norms2(B::RoundedBody)
    G = Matrix(B.Q)  # m × S: row i is (C R aᵢ)ᵀ
    W = G / B.F.U    # rows (U⁻ᵀ c)ᵀ
    return B.aa .- vec(sum(abs2, W; dims = 2))
end

function center(B::RoundedBody)
    m, n = size(B.MR)
    r = sqrt.(max.(projected_norms2(B), 0.0))
    model = JuMP.Model(HiGHS.Optimizer); JuMP.set_silent(model)
    y = JuMP.@variable(model, [1:n])
    JuMP.@variable(model, 0 <= t <= 1.0e3)
    JuMP.@constraint(model, B.MR * y .+ r .* t .<= B.q)
    JuMP.@constraint(model, B.CR * y .== B.d)
    JuMP.@objective(model, Max, t)
    JuMP.optimize!(model)
    return JuMP.value.(y), JuMP.value(t)
end

function Ma!(B::RoundedBody, i)
    if B.Ma[i] === nothing
        B.Ma[i] = B.MR * B.MRt[:, i]
    end
    return B.Ma[i]
end

mutable struct RChain
    const B::RoundedBody
    const y::Vector{Float64}
    const v::Vector{Float64}
    const slack::Vector{Float64}
    const rate::Vector{Float64}
    const ystart::Vector{Float64}
    const c::Vector{Float64}  # S
    const w::Vector{Float64}  # S
    const L::Float64
    reflections::Int
    abandoned::Int
end
function RChain(B::RoundedBody, y0, L)
    S = size(B.CR, 1); m = length(B.q)
    return RChain(B, copy(y0), similar(y0), zeros(m), zeros(m), similar(y0), zeros(S), zeros(S), L, 0, 0)
end

function project!(B::RoundedBody, v, c)
    mul!(c, B.CR, v)
    ldiv!(B.F, c)
    mul!(v, B.CRt, c, -1.0, 1.0)
    return v
end

function step!(rng, ch::RChain; max_reflections = 1_000_000)
    B = ch.B
    v, y, slack, rate = ch.v, ch.y, ch.slack, ch.rate
    randn!(rng, v)
    project!(B, v, ch.c)
    normalize!(v)
    mul!(slack, B.MR, y); slack .= B.q .- slack
    mul!(rate, B.MR, v)
    copyto!(ch.ystart, y)
    T = randexp(rng) * ch.L
    rv, cv = rowvals(B.CR), nonzeros(B.CR)
    qr_, qv = rowvals(B.Q), nonzeros(B.Q)
    tr, tv = rowvals(B.MRt), nonzeros(B.MRt)
    for _ in 1:max_reflections
        λ, f = Inf, 0
        @inbounds for i in eachindex(rate)
            if rate[i] > 1.0e-12
                l = max(slack[i], 0.0) / rate[i]
                l < λ && (λ = l; f = i)
            end
        end
        t = min(T, λ)
        @inbounds for j in eachindex(y)
            y[j] += t * v[j]
        end
        @inbounds for i in eachindex(slack)
            slack[i] -= t * rate[i]
        end
        T <= λ && return ch
        T -= λ
        slack[f] = 0.0
        # p = a - (CR)ᵀ w with a = row f of MR, w = F⁻¹ CR a
        c = ch.c; fill!(c, 0.0)
        @inbounds for k in nzrange(B.MRt, f)
            j, aj = tr[k], tv[k]
            for l in nzrange(B.CR, j)
                c[rv[l]] += cv[l] * aj
            end
        end
        copyto!(ch.w, c)
        ldiv!(B.F, ch.w)
        pp = B.aa[f] - dot(c, ch.w)
        α = 2 * rate[f] / pp
        @inbounds for k in nzrange(B.MRt, f)
            v[tr[k]] -= α * tv[k]
        end
        mul!(v, B.CRt, ch.w, α, 1.0)
        Ma = Ma!(B, f)
        @inbounds for (i, val) in zip(Ma.nzind, Ma.nzval)
            rate[i] -= α * val
        end
        mul!(rate, B.Q, ch.w, α, 1.0)
        ch.reflections += 1
    end
    copyto!(y, ch.ystart)
    ch.abandoned += 1
    return ch
end

function rchains(B::RoundedBody, y0, L, N, thin; nchains = 4, seed = 1, slacks = false)
    chains = Matrix{Float64}[]
    refl = 0
    for j in 1:nchains
        rng = Xoshiro(seed + j)
        ch = RChain(B, y0, L)
        for _ in 1:(10 * thin)
            step!(rng, ch)
        end
        X = Matrix{Float64}(undef, slacks ? length(B.q) : size(B.R, 1), N)
        for s in 1:N
            for _ in 1:thin
                step!(rng, ch)
            end
            if slacks
                X[:, s] .= B.q .- B.MR * ch.y
            else
                X[:, s] .= B.R * ch.y
            end
        end
        refl += ch.reflections
        push!(chains, X)
    end
    return chains, refl
end

function rburnin(B, y0, L, k)
    rng = Xoshiro(0x6d6d6373)
    for _ in 1:30
        ends = [copy(y0)]
        for _ in 1:(10 + floor(Int, log(k)))
            ch = RChain(B, y0, L)
            for _ in 1:10
                step!(rng, ch)
            end
            push!(ends, copy(ch.y))
        end
        spread = max(maximum(norm(a - b) for a in ends, b in ends), 2 * maximum(e -> norm(e - y0), ends))
        grown = spread > 1.1 * L
        L = max(L, spread)
        grown || break
    end
    return L
end

function rmeasure(B, y0, L; seconds = 60.0, N = 4000)
    t1 = @elapsed rchains(B, y0, L, 20, 1; nchains = 1)
    per_step = t1 / 30
    thin = max(1, floor(Int, seconds / (4 * N * per_step)))
    t = @elapsed chains, refl = rchains(B, y0, L, N, thin)
    d = diagnostics(chains)
    steps = 4 * (N + 10) * thin
    return (;
        ess = d.min_ess, rhat = d.max_rhat, seconds = t, thin, per_step = t / steps,
        reflections = refl / steps, steps_per_ess = 4 * N * thin / d.min_ess, mean = d.mean, mcse = d.mcse_mean,
    )
end


# The analytic center of {M x ≤ q, C x = d}, by damped Newton from a feasible interior x, each
# step solved through the block-diagonal H and the S × S matrix C H⁻¹ Cᵀ
function analytic_center(M, q, C, x; iterations = 100, verbose = false)
    f(x) = (s = q .- M * x; all(>(0), s) ? -sum(log, s) : Inf)
    for it in 1:iterations
        s = q .- M * x
        g = M' * (1 ./ s)
        H = sparse(M' * Diagonal(1 ./ s .^ 2) * M)
        Hi = inverse_sqrt(H; power = -1.0)
        K = Matrix(C * Hi * C')
        μ = -(Symmetric(K) \ (C * (Hi * g)))
        dx = -(Hi * (g .+ C' * μ))
        dec = -dot(g, dx)
        verbose && @printf("    Newton %d: decrement %.3g\n", it, dec)
        dec < 1.0e-8 && return x, s
        Mdx = M * dx
        tmax = minimum((s[i] / Mdx[i] for i in eachindex(s) if Mdx[i] > 0); init = Inf)
        t = min(1.0, 0.99 * tmax)
        f0 = f(x)
        while f(x .+ t .* dx) > f0 - 0.25 * t * dec && t > 1.0e-12
            t /= 2
        end
        x = x .+ t .* dx
    end
    return x, q .- M * x
end

# Rounding from the Chebyshev center, then `pilots` pilot runs that rescale every row by
# the spread of its slack
function rounded(P::Polytope; pilots = 0, pilot_seconds = 20.0, verbose = true)
    M, q = constraint_rows(P)
    k = length(P.lower) - size(P.C, 1)
    # Chebyshev center in x: one body with τ = 1 gives it (R = H^{-1/2} with H = MᵀM)
    t0 = @elapsed begin
        B = RoundedBody(P, ones(length(q)))
        y0, r = center(B)
        x0 = B.R * y0
        xa, τ = analytic_center(M, q, sparse(P.C), x0)
        B = RoundedBody(P, τ)
        y0, r = center(B)
    end
    verbose && @printf("  analytic-center (Dikin) rounding %.1f s, r = %.3g\n", t0, r)
    tp = 0.0
    for p in 1:pilots
        tp += @elapsed begin
            L = 2 * sqrt(k) * r
            res = rmeasure(B, y0, L; seconds = pilot_seconds, N = 200)
            Sl = reduce(hcat, rchains(B, y0, L, 200, res.thin; nchains = 2, slacks = true)[1])
            τ = vec(std(Sl; dims = 2))
            τ = max.(τ, 1.0e-6 * maximum(τ))
            x0 = B.R * y0
            B = RoundedBody(P, τ)
            y0, r = center(B)
        end
        verbose && @printf("  pilot %d: r = %.3g, %.1f reflections per step, %.0f steps per ESS\n", p, r, res.reflections, res.steps_per_ess)
    end
    return B, y0, r, k, t0 + tp
end

function rmain(P::Polytope; name = "", pilots = 0, seconds = 60.0)
    @printf("%s: n = %d, rows = %d\n", name, length(P.lower), size(constraint_rows(P)[1], 1))
    B, y0, r, k, tsetup = rounded(P; pilots)
    lf = parse(Float64, get(ENV, "LFACTOR", "1"))
    tl = 0.0
    L = lf * 2 * sqrt(k) * r
    res = rmeasure(B, y0, L; seconds)
    @printf(
        "  setup %.0f s; L = %.3g; min ESS %.0f in %.1f s: %.3g ESS/s, R̂ %.3f, %.3g ms per step, %.1f reflections per step, %.1f steps per ESS\n",
        tsetup + tl, L, res.ess, res.seconds, res.ess / res.seconds, res.rhat, 1000 * res.per_step, res.reflections, res.steps_per_ess
    )
    return res
end

if abspath(PROGRAM_FILE) == abspath(joinpath(@__DIR__, "rounded_billiard.jl"))
    S = parse(Int, ARGS[1])
    kind = get(ARGS, 2, "study")
    seconds = parse(Float64, get(ARGS, 3, "60"))
    P = kind == "study" ? food_web(S) : thin_food_web(S, parse(Float64, kind))[1]
    rmain(P; name = "S = $S ($kind)", seconds)
end
