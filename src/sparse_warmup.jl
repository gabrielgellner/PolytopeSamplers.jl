"""
    SparseWarmup

A polytope prepared by [`sparse_warmup`](@ref) for the billiard walk and CRHMC in its
original variables. Points are `x = center + R * y` for `y` in `{y : G y ≤ h, E y = 0}`: `y` has one
coordinate per variable left after `sparse_warmup` fixes some and substitutes others, and
the equalities `E y = 0` hold the walk in the polytope's affine hull. `R` is sparse, so `G`
and `E` keep the sparsity of the constraints.

- `polytope`: the [`Polytope`](@ref) sampled.
- `center`: the analytic center of the polytope, the point `y = 0`.
- `R`, `Rinv`: the rounding `R = T H^{-1/2}`, with `T` the substitution of the variables
  left, and `H^{1/2}` applied to those variables' values, for the Hessian
  `H = Σᵢ mᵢ mᵢᵀ / sᵢ²` of the logarithmic barrier at the center, over the unit rows `mᵢ`
  of the bounds and inequalities with slacks `sᵢ`. The unit ball in `y` is the Dikin
  ellipsoid, which lies inside the polytope.
- `G`, `h`: the bounds and inequalities in `y`, with unit rows.
- `E`: the equalities in `y`, independent rows.
- `radius`: the radius of a ball around `y = 0` inside the polytope, at least 1.
- `fixed`: the variables fixed by equal bounds, by inequalities that hold with equality or
  by the equalities, at their values in `center`.
"""
struct SparseWarmup <: AbstractModel
    polytope::Polytope{SparseMatrixCSC{Float64, Int}}
    center::Vector{Float64}
    R::SparseMatrixCSC{Float64, Int}
    Rinv::SparseMatrixCSC{Float64, Int}
    G::SparseMatrixCSC{Float64, Int}
    h::Vector{Float64}
    E::SparseMatrixCSC{Float64, Int}
    radius::Float64
    fixed::Vector{Int}
    # Read-only matrices of the billiard walk, shared by chains: Gᵀ (whose columns are the
    # facet normals), Eᵀ, the Cholesky factor of E Eᵀ, G Eᵀ and G Gᵀ
    Gt::SparseMatrixCSC{Float64, Int}
    Et::SparseMatrixCSC{Float64, Int}
    F::Cholesky{Float64, Matrix{Float64}}
    GE::SparseMatrixCSC{Float64, Int}
    GG::SparseMatrixCSC{Float64, Int}
end

dimension(w::SparseWarmup) = size(w.G, 2) - size(w.E, 1)
fixed_coordinates(w::SparseWarmup) = w.fixed

function Base.show(io::IO, w::SparseWarmup)
    print(io, "SparseWarmup on a ", dimension(w), "-dimensional slice of a ")
    print(io, nvars(w.polytope), "-variable polytope with ", size(w.G, 1), " bounds and inequalities")
    return
end

"""
    sparse_warmup(P::Polytope; optimizer = HiGHS.Optimizer, atol = 1e-8)

Prepare a polytope with many variables and sparse constraints for the billiard walk and
CRHMC, which then move in the original variables: the [`SparseWarmup`](@ref). Unlike [`warmup`](@ref),
it keeps every constraint sparse and forms no `k × k` matrix, and it solves one linear
program, for the center of the largest ball in the polytope (more when inequalities hold
with equality, see below). From there it finds the
analytic center by Newton's method and rounds the polytope by the Dikin ellipsoid there.
[`BilliardWalk`](@ref) (the default) and [`CRHMC`](@ref) sample a `SparseWarmup`.

On the food webs of `examples/foodweb_study.jl` it took 0.43 s at 100 species (3077
variables) and 9.7 s at 200 (12 341 variables), where `warmup` took 7 minutes and more than
30 minutes. The billiard walk then needed about 10 steps per effective sample, at
`O(m + n)` per reflection for `m` bounds and inequalities and `n` variables, and its steps
grow longer with the polytope. A CRHMC step costs `O(m + n + p³)` for `p` equalities and
needed 125 to 531 steps per effective sample, at 0.14 ms per step at 30 species and 7.3 ms
at 200. The two tie at about 3000 variables, CRHMC gave 4 to 5 times the effective samples
per second at 12 341, and `warmup`'s billiard walk is faster below about 1000 (see the Large food
webs section of the samplers page).

The rounding works block by block: variables that share an inequality form a block, and a
block of `b` variables costs `O(b³)`. Food webs, whose inequalities each couple two
variables, and flux models, whose constraints are bounds and equalities, have blocks of 1
or 2; a polytope with dense inequalities has one block of every variable, and `warmup`
suits it better. Blocks of more than 1000 variables raise an `ArgumentError`.

Every variable needs finite lower and upper bounds. Fixed variables (equal bounds) and
dependent equalities are allowed. When the largest ball in the polytope has radius below
`atol`, one more linear program finds the inequalities that hold with equality over the
polytope (Freund, Roundy & Todd 1985, as in `warmup`), and they join the equalities; this
repeats, up to 5 times, while the ball stays that small. A row of one variable fixes it, a row of two
substitutes one for the other, and fixed and substituted variables leave the problem; the
other rows join the equalities, whose `p × p` matrix every step factors. On a 100-species
food web whose growth rates lie on the edge of its feasible set, 1587 of the 3077 variables
left this way, and the 100 explicit equalities kept `p` at 99. The
polytope must then have width above `atol` in every other direction, or an
`ArgumentError` suggests [`warmup`](@ref).
"""
function sparse_warmup(P::Polytope; optimizer = HiGHS.Optimizer, atol::Real = 1.0e-8)
    P = sparse_matrices(P)
    n = nvars(P)
    all(isfinite, P.lower) && all(isfinite, P.upper) ||
        throw(ArgumentError("sparse_warmup needs finite lower and upper bounds on every variable"))
    all(P.lower .<= P.upper) || throw(ArgumentError("the polytope is empty: a lower bound exceeds its upper bound"))
    red = Reduction(P.lower, P.upper)
    # The rows of `A` found to hold with equality, kept as equalities, and those of two
    # variables, substituted
    equal, substituted = Int[], Int[]
    # the equalities, `p × n` for `p` rows, dense for the pivoted QR of `independent_rows`
    C, d = unit_rows(Matrix(P.C), P.d, P.cnorms)
    A, b = unit_rows(P.A, P.b, P.anorms)
    rounds = 0
    while true
        T, x0, roots = substitution(red)
        X = [C; Matrix(A[equal, :])]
        Ceq, deq = independent_rows(X * T, [d; b[equal]] .- X * x0; atol)
        M, q, origin = reduced_rows(P, A, b, red, T, x0, [equal; substituted])
        M, q, ρ, E0, keep = rows_on_slice(M, q, Ceq, deq, atol)
        # A variable whose bounds are constant on the slice is fixed by the equalities
        bylaw = unique(red.root[-o] for o in origin[setdiff(eachindex(origin), keep)] if o < 0)
        origin = origin[keep]
        xc, r = sparse_chebyshev_center(M, q, ρ, Ceq, deq, optimizer)
        r > atol && return rounded_warmup(P, red, T, x0, roots, M, q, E0, xc, bylaw)
        # Inequalities that hold with equality over the polytope, as in `chebyshev_slice` of
        # `warmup`. A row of one coordinate of `y` fixes it, as a bound does; a row of two
        # substitutes one for the other; the other rows of `A` join the equalities. Another
        # program follows while the ball stays small, as one can leave rows whose slack is
        # near the solver's tolerance.
        rounds += 1
        tight = rounds <= MAX_EQUALITY_ROUNDS ? sparse_implicit_equalities(M, q, Ceq, deq, optimizer) : Int[]
        isempty(tight) && throw(ArgumentError(thin_error(atol)))
        Mt = sparse(M')
        rv, nz = rowvals(Mt), nonzeros(Mt)
        for i in tight
            range = nzrange(Mt, i)
            # the roots of `y` here, which earlier rows of this round may have fixed or joined
            if length(range) == 1
                l = only(range)
                fix!(red, roots[rv[l]], q[i] / nz[l])
            elseif length(range) == 2 && origin[i] > 0
                k, l = range
                relate!(red, roots[rv[k]], nz[k], roots[rv[l]], nz[l], q[i])
                push!(substituted, origin[i])
            else
                origin[i] > 0 && push!(equal, origin[i])
            end
        end
    end
    return
end

# Variables written in terms of the free ones: each variable `j` is fixed at `β[j]`
# (`root[j] == 0`) or is `x_j = α[j] x_r + β[j]` for its root `r = root[j]`, a free variable
# with `root[r] == r`. `members[r]` are the variables with root `r`. Substituting an
# equality of two variables joins their roots, as PolytopeSamplerMatlab removes the
# variables that its presolve fixes and PolyRound removes those of two-variable equalities.
struct Reduction
    root::Vector{Int}
    α::Vector{Float64}
    β::Vector{Float64}
    members::Dict{Int, Vector{Int}}
end

function Reduction(lower, upper)
    n = length(lower)
    root = [lower[j] == upper[j] ? 0 : j for j in 1:n]
    α = [r == 0 ? 0.0 : 1.0 for r in root]
    β = [r == 0 ? lower[j] : 0.0 for (j, r) in enumerate(root)]
    return Reduction(root, α, β, Dict(r => [r] for r in root if r != 0))
end

# Fix the root `r`, and so its members, at `v`; nothing when it is already fixed
function fix!(red::Reduction, r, v)
    haskey(red.members, r) || return red
    for j in pop!(red.members, r)
        red.root[j] = 0
        red.β[j] += red.α[j] * v
        red.α[j] = 0.0
    end
    return red
end

# Impose `a x_r + c x_s = q` on the roots `r` and `s` as they were when the row was found:
# both are written through their current roots, and one root is substituted for the other,
# dividing by the larger coefficient. A relation on one root fixes it; one that no longer
# involves a free root, or whose coefficients cancel, holds already.
function relate!(red::Reduction, r, a, s, c, q)
    # `a x_r = a (α_r x_ρ + β_r)`
    terms = Dict{Int, Float64}()
    for (j, coef) in ((r, a), (s, c))
        q -= coef * red.β[j]
        red.root[j] == 0 || (terms[red.root[j]] = get(terms, red.root[j], 0.0) + coef * red.α[j])
    end
    scale = abs(a) + abs(c)
    filter!(t -> abs(last(t)) > ROW_TOL * scale, terms)
    isempty(terms) && return red
    if length(terms) == 1
        ρ, coef = only(terms)
        return fix!(red, ρ, q / coef)
    end
    (ρ, cρ), (σ, cσ) = terms
    # substitute the root with the larger coefficient: x_σ = (q - cρ x_ρ) / cσ
    abs(cρ) > abs(cσ) && ((ρ, cρ, σ, cσ) = (σ, cσ, ρ, cρ))
    moved = pop!(red.members, σ)
    for j in moved
        red.root[j] = ρ
        red.β[j] += red.α[j] * q / cσ
        red.α[j] *= -cρ / cσ
    end
    append!(red.members[ρ], moved)
    return red
end

# `x = x0 + T y` for the free roots `roots`, one coordinate of `y` each: `T` is `n × nf`
# with one entry per variable that is not fixed
function substitution(red::Reduction)
    roots = sort!(collect(keys(red.members)))
    col = Dict(r => k for (k, r) in enumerate(roots))
    J = findall(!=(0), red.root)
    T = sparse(J, [col[red.root[j]] for j in J], red.α[J], length(red.root), length(roots))
    return T, copy(red.β), roots
end

# The bounds of the variables that are not fixed and the inequalities of `P` other than the
# rows `skip`, in `y` for `x = x0 + T y`, as unit rows of `M y ≤ q`, and the origin of each
# row: `-j` for a bound of variable `j`, `i` for row `i` of `A`
function reduced_rows(P::Polytope, A, b, red::Reduction, T, x0, skip)
    J = findall(!=(0), red.root)
    rows = setdiff(axes(A, 1), skip)
    TJ = T[J, :]
    M = [TJ; -TJ; A[rows, :] * T]
    q = [P.upper[J] .- x0[J]; x0[J] .- P.lower[J]; b[rows] .- A[rows, :] * x0]
    M, q = unit_rows(M, q)
    return M, q, [-J; -J; rows]
end

# The `SparseWarmup` of `P` from the rows `M y ≤ q`, `E0 y = deq` in `y`, for
# `x = x0 + T y`, and an interior point `xc` of them: the analytic center and the Dikin
# rounding there. `bylaw` are the roots that the equalities fix.
function rounded_warmup(P, red::Reduction, T, x0, roots, M, q, E0, xc, bylaw)
    n, nf = nvars(P), length(roots)
    blocks = coupled_blocks(M, nf)
    # Coordinates in no row are fixed by the equalities, and get 1 on the diagonal of the
    # barrier Hessian
    pinned = findall(j -> isempty(nzrange(M, j)), 1:nf)
    xa = analytic_center(M, q, E0, xc, blocks, pinned)
    τ = q .- M * xa
    H = barrier_hessian(M, τ, pinned)
    R = block_power(H, blocks, -0.5)
    Rinv = block_power(H, blocks, 0.5)
    G = M * R
    ν = row_norms(G)
    G = Diagonal(1 ./ ν) * G
    h = τ ./ ν
    E = E0 * R
    F = equality_factor(E)
    # `T R` maps `y` into all `n` variables, and `Rinv` reads `y` from the roots, which
    # have `x_r = y_r`
    S = sparse(1:nf, roots, ones(nf), nf, n)
    fixed = sort!([findall(==(0), red.root); (j for r in bylaw for j in red.members[r])...])
    return SparseWarmup(
        P, x0 .+ T * xa, T * R, Rinv * S, G, h, E, minimum(h; init = Inf), fixed,
        sparse(G'), sparse(E'), F, G * E', G * G',
    )
end
const MAX_EQUALITY_ROUNDS = 5

thin_error(atol) = "the polytope has width below atol = $atol in some direction of its equalities' null space; use warmup, which measures widths by linear programs"

# The rows of `M x ≤ q` that vary on the slice `Ceq x = deq`, with the norms `ρ` of their
# projections onto it, the equalities as a sparse matrix, and the indices of the rows kept.
# The others, such as the bounds of a variable the equalities fix, are constant there and
# constrain nothing; they must hold within `atol` at a point of the slice.
function rows_on_slice(M, q, Ceq, deq, atol)
    E0 = sparse(Ceq)
    ρ = projected_norms(M, E0, equality_factor(E0))
    keep = findall(>(ROW_TOL), ρ)
    if length(keep) < length(ρ)
        x0 = isempty(deq) ? zeros(size(M, 2)) : pinv(Ceq) * deq
        all(i -> q[i] - dot(view(M, i, :), x0) >= -atol, setdiff(eachindex(ρ), keep)) ||
            throw(ArgumentError("the polytope is empty"))
    end
    return M[keep, :], q[keep], ρ[keep], E0, keep
end

# The rows of `M x ≤ q` that hold with equality over `{x : M x ≤ q, Ceq x = deq}`, from the
# one linear program of `implicit_equalities` (Freund, Roundy & Todd 1985), on the sparse
# rows in the original variables: maximize `Σ tᵢ - θ / (4Θ)` subject to `M y + t ≤ θ q`,
# `Ceq y = θ deq`, `0 ≤ t ≤ 1` and `1 ≤ θ ≤ Θ`. A row whose slack never exceeds the solver's
# accuracy counts as an equality. PolytopeSamplerMatlab finds these rows from an analytic
# center instead (code/prepare/Polytope.m, extract_collapsed_variables).
function sparse_implicit_equalities(M, q, Ceq, deq, optimizer)
    m, n = size(M)
    model = lp(optimizer)
    y = @variable(model, [1:n])
    t = @variable(model, [1:m], lower_bound = 0, upper_bound = 1)
    Θ = 1 / (2 * THIN_TOL)
    θ = @variable(model, lower_bound = 1, upper_bound = Θ)
    for (i, e) in enumerate(row_expressions(M, y))
        @constraint(model, e + t[i] - q[i] * θ <= 0)
    end
    for (i, e) in enumerate(row_expressions(Ceq, y))
        @constraint(model, e - deq[i] * θ == 0)
    end
    @objective(model, MAX_SENSE, sum(t) - θ / (4Θ))
    solve!(model)
    is_solved_and_feasible(model) || lp_error(model, "implicit-equality")
    return findall(<(0.5), value.(t))
end

# The Cholesky factor of `E Eᵀ` for independent rows `E`
function equality_factor(E)
    F = cholesky(Symmetric(Matrix(E * E')); check = false)
    issuccess(F) || throw(ArgumentError("the equalities are numerically dependent after rounding"))
    return F
end

# The norm of each row of `M` projected onto the null space of `E`:
# `‖mᵢ‖² - (E mᵢ)ᵀ (E Eᵀ)⁻¹ (E mᵢ)`, from the rows of `M Eᵀ U⁻¹` for `E Eᵀ = Uᵀ U`
function projected_norms(M, E, F)
    norms2 = vec(sum(abs2, M; dims = 2))
    if size(E, 1) > 0
        W = Matrix(M * E')
        rdiv!(W, F.U)
        norms2 .-= vec(sum(abs2, W; dims = 2))
    end
    return sqrt.(max.(norms2, 0.0))
end

# The center and radius of the largest ball in `{x : M x ≤ q, Ceq x = deq}` within the
# affine hull, whose rows have the projected norms `ρ`, from one linear program
function sparse_chebyshev_center(M, q, ρ, Ceq, deq, optimizer)
    m, n = size(M)
    model = lp(optimizer)
    x = @variable(model, [1:n])
    t = @variable(model, lower_bound = 0)
    Mt = sparse(M')
    rv, nz = rowvals(Mt), nonzeros(Mt)
    for i in 1:m
        e = AffExpr(0.0)
        for l in nzrange(Mt, i)
            add_to_expression!(e, nz[l], x[rv[l]])
        end
        add_to_expression!(e, ρ[i], t)
        @constraint(model, e <= q[i])
    end
    for i in eachindex(deq)
        @constraint(model, linear_expression(view(Ceq, i, :), x) == deq[i])
    end
    @objective(model, MAX_SENSE, t)
    solve!(model)
    if !is_solved_and_feasible(model)
        infeasible(model) && throw(ArgumentError("the polytope is empty"))
        lp_error(model, "Chebyshev-center")
    end
    return value.(x), value(t)
end

# The blocks of variables that share a row of `M` (the connected components of the pattern
# of `Mᵀ M`), within which the barrier Hessian is dense
function coupled_blocks(M, n)
    parent = collect(1:n)
    function root(i)
        while parent[i] != i
            parent[i] = parent[parent[i]]
            i = parent[i]
        end
        return i
    end
    Mt = sparse(M')
    rv = rowvals(Mt)
    for i in axes(M, 1)
        range = nzrange(Mt, i)
        isempty(range) && continue
        a = root(rv[first(range)])
        for l in range
            b = root(rv[l])
            b != a && (parent[b] = a)
        end
    end
    groups = Dict{Int, Vector{Int}}()
    for i in 1:n
        push!(get!(() -> Int[], groups, root(i)), i)
    end
    blocks = collect(values(groups))
    largest = maximum(length, blocks; init = 0)
    largest <= MAX_BLOCK ||
        throw(ArgumentError("the inequalities couple $largest variables into one block, above the $MAX_BLOCK of sparse_warmup; use warmup"))
    return blocks
end

const MAX_BLOCK = 1000

# The barrier Hessian `Mᵀ diag(1/s²) M`, with 1 on the diagonal of the fixed variables, whose
# directions the equalities remove
function barrier_hessian(M, s, fixed)
    H = M' * Diagonal(1 ./ s .^ 2) * M
    for j in fixed
        H[j, j] += 1.0
    end
    return H
end

# `H^p` for a positive definite `H` that is block diagonal over `blocks`, by the eigenvalues
# of each block
function block_power(H::SparseMatrixCSC, blocks, p)
    I_, J_, V_ = Int[], Int[], Float64[]
    for idx in blocks
        vals, vecs = eigen(Symmetric(Matrix(H[idx, idx])))
        B = vecs * Diagonal(vals .^ p) * vecs'
        for (b, j) in enumerate(idx), (a, i) in enumerate(idx)
            push!(I_, i)
            push!(J_, j)
            push!(V_, B[a, b])
        end
    end
    n = size(H, 1)
    return sparse(I_, J_, V_, n, n)
end

# The analytic center of `{x : M x ≤ q, E x = d}`, which maximizes `Σ log(q - M x)`, by damped
# Newton steps from the interior point `x` (Boyd & Vandenberghe 2004, §10.2). Each step solves
# with the block-diagonal barrier Hessian and the `p × p` matrix `E H⁻¹ Eᵀ`, and the step
# length backtracks from the largest step that stays inside. PolytopeSamplerMatlab finds the
# analytic center the same way, with sparse Cholesky factors (code/prepare/analyticCenter.m).
# The rounding needs only an interior point: the Dikin ellipsoid lies inside the polytope
# at every interior point, and is roundest at the center.
function analytic_center(M, q, E, x, blocks, fixed; iterations = 100, tol = 1.0e-8)
    barrier(x) = (s = q .- M * x; all(>(0), s) ? -sum(log, s) : Inf)
    for _ in 1:iterations
        s = q .- M * x
        g = M' * (1 ./ s)
        Hi = block_power(barrier_hessian(M, s, fixed), blocks, -1)
        if size(E, 1) > 0
            K = Symmetric(Matrix(E * Hi * E'))
            μ = -(cholesky(K) \ (E * (Hi * g)))
            dx = -(Hi * (g .+ E' * μ))
        else
            dx = -(Hi * g)
        end
        decrement = -dot(g, dx)
        decrement < tol && break
        Mdx = M * dx
        tmax = minimum((s[i] / Mdx[i] for i in eachindex(s) if Mdx[i] > 0); init = Inf)
        t = min(1.0, 0.99 * tmax)
        f0 = barrier(x)
        while barrier(x .+ t .* dx) > f0 - t * decrement / 4 && t > 1.0e-12
            t /= 2
        end
        x = x .+ t .* dx
    end
    return x
end
