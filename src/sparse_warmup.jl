"""
    SparseWarmup

A polytope prepared by [`sparse_warmup`](@ref) for the billiard walk and CRHMC in its
original variables. Points are `x = center + R * y` for `y` in `{y : G y ≤ h, E y = 0}`: `y` has one
coordinate per variable, and the equalities `E y = 0` hold the walk in the polytope's affine
hull. `R` is sparse, so `G` and `E` keep the sparsity of the constraints.

- `polytope`: the [`Polytope`](@ref) sampled.
- `center`: the analytic center of the polytope, the point `y = 0`.
- `R`, `Rinv`: the rounding `R = H^{-1/2}` and its inverse `H^{1/2}`, for the Hessian
  `H = Σᵢ mᵢ mᵢᵀ / sᵢ²` of the logarithmic barrier at the center, over the unit rows `mᵢ`
  of the bounds and inequalities with slacks `sᵢ`. The unit ball in `y` is the Dikin
  ellipsoid, which lies inside the polytope.
- `G`, `h`: the bounds and inequalities in `y`, with unit rows.
- `E`: the equalities in `y`, independent rows.
- `radius`: the radius of a ball around `y = 0` inside the polytope, at least 1.
- `fixed`: the variables whose lower and upper bounds are equal.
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
program, for the center of the largest ball in the polytope. From there it finds the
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
dependent equalities are allowed. The polytope must have width above `atol` in every
direction of its equalities' null space; inequalities that hold with equality over the
polytope raise an `ArgumentError`, as finding them takes the linear programs of `warmup`.
"""
function sparse_warmup(P::Polytope; optimizer = HiGHS.Optimizer, atol::Real = 1.0e-8)
    P = sparse_matrices(P)
    n = nvars(P)
    all(isfinite, P.lower) && all(isfinite, P.upper) ||
        throw(ArgumentError("sparse_warmup needs finite lower and upper bounds on every variable"))
    all(P.lower .<= P.upper) || throw(ArgumentError("the polytope is empty: a lower bound exceeds its upper bound"))
    fixed = findall(P.lower .== P.upper)
    # the equalities, `p × n` for `p` rows, dense for the pivoted QR of `independent_rows`
    C, d = unit_rows(Matrix(P.C), P.d, P.cnorms)
    Ceq, deq = independent_rows([C; coordinate_rows(fixed, n)], [d; P.lower[fixed]]; atol)
    E0 = sparse(Ceq)
    M, q = inequality_rows(P, fixed)
    F0 = equality_factor(E0)
    # Rows that are constant on the affine hull of the equalities, such as the bounds of a
    # variable the equalities fix, constrain nothing there
    ρ = projected_norms(M, E0, F0)
    keep = findall(>(ROW_TOL), ρ)
    if length(keep) < length(ρ)
        x0 = isempty(deq) ? zeros(n) : pinv(Ceq) * deq
        all(i -> q[i] - dot(view(M, i, :), x0) >= -atol, setdiff(eachindex(ρ), keep)) ||
            throw(ArgumentError("the polytope is empty"))
        M, q, ρ = M[keep, :], q[keep], ρ[keep]
    end
    xc, r = sparse_chebyshev_center(M, q, ρ, Ceq, deq, optimizer)
    r > atol || throw(ArgumentError("the polytope has width below atol = $atol in some direction, so some of its inequalities hold with equality over it; use warmup, which finds them"))
    blocks = coupled_blocks(M, n)
    xa = analytic_center(M, q, E0, xc, blocks, fixed)
    xa[fixed] .= P.lower[fixed]
    τ = q .- M * xa
    H = barrier_hessian(M, τ, fixed)
    R = block_power(H, blocks, -0.5)
    Rinv = block_power(H, blocks, 0.5)
    G = M * R
    ν = row_norms(G)
    G = Diagonal(1 ./ ν) * G
    h = τ ./ ν
    E = E0 * R
    F = equality_factor(E)
    return SparseWarmup(
        P, xa, R, Rinv, G, h, E, minimum(h; init = Inf), fixed,
        sparse(G'), sparse(E'), F, G * E', G * G',
    )
end

# The bounds of the variables not in `fixed` and the inequalities of `P`, as the unit rows of
# `M x ≤ q` in a sparse matrix
function inequality_rows(P::Polytope, fixed)
    n = nvars(P)
    free = setdiff(1:n, fixed)
    nf = length(free)
    A, b = unit_rows(P.A, P.b, P.anorms)
    M = [
        sparse(1:nf, free, ones(nf), nf, n);
        sparse(1:nf, free, -ones(nf), nf, n);
        sparse(A)
    ]
    return M, [P.upper[free]; -P.lower[free]; b]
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
