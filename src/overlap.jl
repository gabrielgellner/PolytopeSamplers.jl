"""
    intersect(P::Polytope, Q::Polytope)

The polytope of the points in both `P` and `Q`, over the same variables: the tighter of each
pair of bounds, and the inequalities and equalities of both. Rows that the other polytope
makes redundant are kept; [`warmup`](@ref) removes them. When the bounds of a coordinate do
not overlap, that coordinate is held at the larger lower bound and an inequality caps it at
the smaller upper bound, so the result is empty; check with [`isempty`](@ref
Base.isempty(::Polytope)).

# Examples
```julia
P = Polytope([0.0, 0.0], [2.0, 2.0])
Q = Polytope([1.0, 1.0], [3.0, 3.0]; A = [1.0 1.0], b = [3.0])
intersect(P, Q)  # the triangle 1 ≤ x₁, x₂ ≤ 2, x₁ + x₂ ≤ 3
```
"""
function Base.intersect(P::Polytope, Q::Polytope)
    n = nvars(P)
    nvars(Q) == n || throw(DimensionMismatch("P has $n variables, Q has $(nvars(Q))"))
    lower = max.(P.lower, Q.lower)
    upper = min.(P.upper, Q.upper)
    crossed = findall(lower .> upper)
    # A coordinate whose bounds cross is held at its lower bound and capped below it by a row
    E = zeros(length(crossed), n)
    for (r, i) in enumerate(crossed)
        E[r, i] = 1.0
    end
    e = upper[crossed]
    upper[crossed] .= lower[crossed]
    return Polytope(lower, upper, [P.A; Q.A; E], [P.b; Q.b; e], [P.C; Q.C], [P.d; Q.d])
end

"""
    retained_fraction([rng], P::Polytope, steps...; error = 0.1, nchains = 4, n = 500,
                      max_n = 1_000_000, atol = 1e-8, optimizer = HiGHS.Optimizer, kwargs...)

The share of the volume of `P` that each step of added constraints keeps. Each step is a
pair `(A, b)` of inequalities `A * x .<= b` (a vector and a number for one row), or a
[`Polytope`](@ref), whose bounds, inequalities and equalities all join. The steps nest:
step `i` cuts the polytope `Pᵢ₋₁` left by the steps before it, and its fraction is
`vol(Pᵢ) / vol(Pᵢ₋₁)`. `retained_fraction(P, Q)` gives the share of `P` that lies in `Q`;
with `retained_fraction(Q, P)` it describes how two polytopes overlap. `P` must be bounded
and not empty. For a `P` with equalities, volumes are those of the slice `P` lies on, as in
[`volume`](@ref).

Each step has a `status`:

- `:redundant`: every added constraint holds on all of `Pᵢ₋₁`, found by two linear programs
  per row; the fraction is exactly 1.
- `:empty`: `Pᵢ` has no points, found by one linear program; the fraction is exactly 0.
- `:lower_dimensional`: `Pᵢ` lies in a face or slice of `Pᵢ₋₁` (an added constraint reaches
  `Pᵢ₋₁` only within `atol` of its boundary, or an added equality cuts it), so `Pᵢ` has
  volume 0 in the dimension of `Pᵢ₋₁` and the fraction is 0.
- `:partial`: the fraction is estimated, with a standard error.
- `:skipped`: an earlier step left nothing; the fraction is `NaN`.

A partial step adds its inequalities one at a time and lowers each from the maximum of its
left side over the polytope to its right side through thresholds `t₁ > t₂ > …`, each chosen
so that the next body keeps about a quarter of the last, from pilot chains. Each ratio is
estimated as in [`volume`](@ref): coordinate hit-and-run chains on one body, in the
coordinates of its own [`warmup`](@ref), count the share of their states inside the next,
and lengthen until R̂ of the constraint's left side is below 1.01 and the ratio's Monte
Carlo standard error meets its share of `error`. A step that keeps a share `f` takes about
`log(f) / log(1/4)` phases, so a small overlap costs a few more phases, each one warmup and
chains of `n` to `max_n` sweeps. The other keyword arguments go to each `warmup`;
`rounding = :barrier` makes them cheaper on large polytopes.

Returns a named tuple, with one entry per step in each vector:

- `fraction`, `log_fraction`, and `log_stderr`, the standard error of `log_fraction`, at
  most `error` when the step converged (0 for an exact fraction);
- `cumulative` and `cumulative_log_stderr`: the share of `P` kept after each step, and the
  standard error of its logarithm (the phases are independent);
- `status`;
- `phases`: the number of ratios estimated;
- `polytopes`: the polytopes `P₁, P₂, …`;
- `converged`: whether every ratio reached its error before keeping `max_n` sweeps per
  chain.

# Examples
```julia
square = Polytope(zeros(2), ones(2))
r = retained_fraction(Xoshiro(1), square, ([1.0, 1.0], 1.0), ([1.0, -1.0], 0.0))
r.fraction    # about [0.5, 0.5]
r.cumulative  # about [0.5, 0.25]
r.status      # [:partial, :partial]
```
"""
function retained_fraction(
        rng::AbstractRNG, P::Polytope, steps...; error::Real = 0.1, nchains::Integer = 4,
        n::Integer = 500, max_n::Integer = 1_000_000, atol::Real = 1.0e-8,
        optimizer = HiGHS.Optimizer, kwargs...,
    )
    error > 0 || throw(ArgumentError("error must be positive, got $error"))
    nchains >= 2 || throw(ArgumentError("nchains must be at least 2 for R̂, got $nchains"))
    n >= 10 || throw(ArgumentError("n must be at least 10 for R̂, got $n"))
    max_n >= n || throw(ArgumentError("max_n must be at least n"))
    cuts = map(s -> step_rows(s, nvars(P)), steps)
    # Throws when P is empty or unbounded; every later body is a subset of P
    build(K) = warmup(rng, K; atol, optimizer, kwargs...)
    w = build(P)
    m = length(cuts)
    fraction, log_fraction, log_stderr = fill(NaN, m), fill(NaN, m), fill(NaN, m)
    status = fill(:skipped, m)
    phases = zeros(Int, m)
    polytopes = Polytope[]
    converged = true
    K = P
    alive = true
    for (i, (A, b, C, d)) in enumerate(cuts)
        prev = K
        K = add_rows(K, A, b, C, d)
        push!(polytopes, K)
        alive || continue
        status[i], ratios = step_fraction(rng, prev, w, A, b, C, d, build; error, nchains, n, max_n, atol, optimizer)
        if status[i] == :partial
            phases[i] = length(ratios)
            log_fraction[i] = sum(r -> log(r[1]), ratios)
            log_stderr[i] = sqrt(sum(r -> (r[2] / r[1])^2, ratios))
            converged &= all(r -> r[3], ratios)
            fraction[i] = exp(log_fraction[i])
        else
            fraction[i] = status[i] == :redundant ? 1.0 : 0.0
            log_fraction[i] = log(fraction[i])
            log_stderr[i] = 0.0
        end
        alive = fraction[i] > 0
        # The warmup of the polytope serves the next step while the polytope is unchanged
        status[i] == :redundant || (w = nothing)
    end
    kept = findlast(!=(:skipped), status)
    cumulative = zeros(m)
    cumulative_log_stderr = zeros(m)
    if kept !== nothing
        cumulative[1:kept] .= exp.(cumsum(log_fraction[1:kept]))
        cumulative_log_stderr[1:kept] .= sqrt.(cumsum(abs2.(log_stderr[1:kept])))
    end
    converged || @warn "retained_fraction: some ratios did not reach their error after $max_n points per chain"
    return (;
        fraction, log_fraction, log_stderr, cumulative, cumulative_log_stderr, status, phases,
        polytopes, converged,
    )
end

retained_fraction(P::Polytope, steps...; kwargs...) = retained_fraction(default_rng(), P, steps...; kwargs...)

# The inequalities `A x ≤ b` and equalities `C x = d` of a step, with rows of unit norm so
# that `atol` is a distance in `x`
function step_rows(step::Polytope, n)
    nvars(step) == n || throw(DimensionMismatch("a step has $(nvars(step)) variables, P has $n"))
    lo = findall(isfinite, step.lower)
    hi = findall(isfinite, step.upper)
    E = zeros(length(lo) + length(hi), n)
    for (r, i) in enumerate(lo)
        E[r, i] = -1.0
    end
    for (r, i) in enumerate(hi)
        E[length(lo) + r, i] = 1.0
    end
    A, b = unit_rows([E; step.A], [-step.lower[lo]; step.upper[hi]; step.b])
    C, d = unit_rows(step.C, step.d)
    return A, b, C, d
end

function step_rows((A, b)::Tuple{AbstractVecOrMat{<:Real}, Union{Real, AbstractVector{<:Real}}}, n)
    M = A isa AbstractVector ? reshape(A, 1, :) : A
    v = b isa Real ? [b] : b
    size(M) == (length(v), n) ||
        throw(DimensionMismatch("a step's A must be $(length(v))×$n to match its b and P, got $(size(M))"))
    all(isfinite, M) && all(isfinite, v) || throw(ArgumentError("a step's A and b must be finite"))
    return (unit_rows(Matrix{Float64}(M), Vector{Float64}(v))..., zeros(0, n), zeros(0))
end

step_rows(step, _) = throw(ArgumentError("a step is a pair (A, b) or a Polytope, got $(typeof(step))"))

# A linear program over a polytope in the scaled variables `y = c .* x` of `warmup`, built
# once per step: `extent` sets its objective for each row, and `cut!` adds a cutting row
struct ExtentModel{M, Y}
    model::M
    y::Y
    c::Vector{Float64}
end

function ExtentModel(P::Polytope, optimizer)
    Q, c = scaled_polytope(P)
    model, y, _ = lp_model(Q, optimizer)
    return ExtentModel(model, y, c)
end

# The minimum and maximum of `a ⋅ x` over the polytope of `e`
function extent(e::ExtentModel, a)
    f = linear_expression(a ./ e.c, e.y)
    return map((MIN_SENSE, MAX_SENSE)) do sense
        @objective(e.model, sense, f)
        solve!(e.model)
        is_solved_and_feasible(e.model) && return value(f)
        lp_error(e.model, "extent")
    end
end

# Add `a ⋅ x ≤ β` to the polytope of `e`, as a row of unit norm in `y` like those of
# `lp_model`, so that the solver's tolerance stays a distance
function cut!(e::ExtentModel, a, β)
    ac = a ./ e.c
    r = norm(ac)
    @constraint(e.model, linear_expression(ac ./ r, e.y) <= β / r)
    return e
end

# `K` with the inequalities `A x ≤ b` and equalities `C x = d` added
add_rows(K, A, b, C = zeros(0, nvars(K)), d = zeros(0)) =
    Polytope(K.lower, K.upper, [K.A; A], [K.b; b], [K.C; C], [K.d; d])

# Of the polytope `K`, whose warmup `w` may be `nothing`, cut by `A x ≤ b` and `C x = d`: the
# step's status and, for `:partial`, a tuple (ratio, standard error, converged) per phase
# (none for the other statuses)
function step_fraction(rng, K, w, A, b, C, d, build; error, nchains, n, max_n, atol, optimizer)
    isempty(add_rows(K, A, b, C, d); optimizer) && return :empty, Tuple{Float64, Float64, Bool}[]
    model = ExtentModel(K, optimizer)
    # An equality that varies over K leaves a slice of lower dimension
    for i in axes(C, 1)
        lo, hi = extent(model, view(C, i, :))
        (lo < d[i] - atol || hi > d[i] + atol) && return :lower_dimensional, Tuple{Float64, Float64, Bool}[]
    end
    # Each inequality on the body left by the cutting rows before it: redundant, cutting, or
    # leaving only a face. A cutting row lowers from its maximum `hi` over that body to `β`.
    cuts = Tuple{Vector{Float64}, Float64, Float64}[]
    for i in axes(A, 1)
        a = A[i, :]
        lo, hi = extent(model, a)
        hi <= b[i] + atol && continue
        lo >= b[i] - atol && return :lower_dimensional, Tuple{Float64, Float64, Bool}[]
        push!(cuts, (a, b[i], hi))
        cut!(model, a, b[i])
    end
    isempty(cuts) && return :redundant, Tuple{Float64, Float64, Bool}[]
    # The pilot chains of every phase come first, so that the error splits over all of them.
    # A phase on `body ∩ {a ⋅ x ≤ t}` sets the next threshold from its chains' values of a ⋅ x
    schedule = Tuple{Vector{CutChain}, Float64}[]
    body = K
    for (a, β, hi) in cuts
        t = hi
        for _ in 1:1000
            wt = t == hi && w !== nothing ? w : build(t == hi ? body : add_rows(body, a', t))
            w = nothing
            chains, s = cut_pilot(rng, wt, a, nchains)
            next = mean(<=(β), s) >= CUT_SHARE_LOW ? β : max(quantile(s, CUT_SHARE), β)
            push!(schedule, (chains, next))
            t = next
            t == β && break
        end
        t == β || throw(ErrorException("retained_fraction: no schedule of thresholds after 1000 phases"))
        body = add_rows(body, a', β)
    end
    target = error / sqrt(length(schedule))
    ratios = map(schedule) do (chains, next)
        r, se, ok = body_ratio(chains, next; target, n, max_n)
        r > 0 || throw(ErrorException("retained_fraction: no point of a phase fell in the next body after $max_n points per chain; raise max_n"))
        (r, se, ok)
    end
    return :partial, ratios
end

# Each body keeps about CUT_SHARE of the last; the last phase reaches the constraint once
# CUT_SHARE_LOW of the pilot points satisfy it, as the last ball of `volume`
const CUT_SHARE = 0.25
const CUT_SHARE_LOW = 0.1

# `nchains` chains on the polytope of `w` and the values of `a ⋅ x` at BALL_PILOT of their
# points, after a burn-in of 100 sweeps
function cut_pilot(rng, w, a, nchains)
    per_chain = cld(BALL_PILOT, nchains)
    chains = [CutChain(Xoshiro(rand(rng, UInt64)), w, a) for _ in 1:nchains]
    s = zeros(per_chain, nchains)
    Threads.@threads for j in 1:nchains
        c = chains[j]
        for _ in 1:100
            sweep!(c)
        end
        for i in 1:per_chain
            sweep!(c)
            s[i, j] = monitor(c)
        end
    end
    return chains, vec(s)
end

# A coordinate hit-and-run chain in the coordinates `z` of a warmup that tracks the linear
# form `a ⋅ x = a ⋅ center + g ⋅ z`, with `g = transformᵀ a`, started at a uniform point of
# the ball of radius `minimum(h)` inside the polytope
mutable struct CutChain
    const rng::Xoshiro
    const warmup::Warmup
    const z::Vector{Float64}
    const slack::Vector{Float64} # h - G z
    const g::Vector{Float64}
    const offset::Float64 # a ⋅ center
    gz::Float64 # g ⋅ z
    sweeps::Int
end

function CutChain(rng, w::Warmup, a)
    check_bounded(w, "retained_fraction")
    z = ball_point!(rng, zeros(size(w.G, 2)), minimum(w.h))
    g = w.transform' * a
    return CutChain(rng, w, z, w.h .- w.G * z, g, dot(a, w.center), dot(g, z), 0)
end

monitor(c::CutChain) = c.offset + c.gz

# One sweep over the coordinates; returns the number of moves that end with `a ⋅ x ≤ next`
function sweep!(c::CutChain, next = -Inf)
    w = c.warmup
    z = c.z
    if c.sweeps % SLACK_REFRESH == 0
        mul!(c.slack, w.G, z)
        c.slack .= w.h .- c.slack
        c.gz = dot(c.g, z)
    end
    c.sweeps += 1
    bound = next - c.offset
    inside = 0
    for j in eachindex(z)
        g = view(w.G, :, j)
        t = uniform(c.rng, chord(c.slack, g)...)
        z[j] += t
        c.gz += t * c.g[j]
        for i in eachindex(c.slack)
            c.slack[i] -= t * g[i]
        end
        inside += c.gz <= bound
    end
    return inside
end
