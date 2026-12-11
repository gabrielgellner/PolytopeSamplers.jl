"""
    Polytope(lower, upper; A, b, C, d)

The convex polytope of points `x` with `lower .<= x .<= upper`, `A * x .<= b` and
`C * x .== d`. Bounds may be infinite as long as the constraints bound the polytope, except
for a [`GaussianTarget`](@ref), which samples unbounded polyhedra too. A
coordinate with `lower[i] == upper[i]` is fixed at that value.

`A`, `b`, `C` and `d` default to no constraints and must be finite. Constraints of the form
`L * x .>= f` are `A = -L, b = -f`. Bounds of magnitude `1e20` or more are infinite, as for
HiGHS.

`A` and `C` are stored dense, or both as `SparseMatrixCSC` when either is sparse. The linear
programs of `isempty`, [`ranges`](@ref) and [`sparse_warmup`](@ref) keep sparse matrices
sparse; [`warmup`](@ref) and [`retained_fraction`](@ref) work on dense copies. At 200 species the food web polytope of `examples/foodweb_study.jl` has 12 146
nonzeros in its `6073 × 12 341` matrix `A`, which takes 600 MB dense.

`isempty(P)` solves a linear program to check whether `P` has any points, and `x in P`
checks a point (see [`isfeasible`](@ref)).

# Examples
```jldoctest
julia> P = Polytope([0.0, 0.0], [1.0, 1.0]; A = [1.0 1.0], b = [1.0])  # a triangle
Polytope in 2 variables with 1 inequalities and 0 equalities

julia> [0.2, 0.3] in P
true

julia> isempty(P)
false
```
"""
struct Polytope{M <: AbstractMatrix{Float64}} <: AbstractModel
    lower::Vector{Float64}
    upper::Vector{Float64}
    A::M
    b::Vector{Float64}
    C::M
    d::Vector{Float64}
    # The norms of the rows of `A` and `C`, which every constraint check divides by
    anorms::Vector{Float64}
    cnorms::Vector{Float64}

    function Polytope(lower, upper, A, b, C, d)
        n = length(lower)
        length(upper) == n ||
            throw(DimensionMismatch("lower has length $n but upper has length $(length(upper))"))
        # PolyRound rejects infinite or NaN constraints (api.py:119-123): an infinite `b`
        # makes every slack infinite, so the rounding stops at once on a wrong ellipsoid
        (any(isnan, lower) || any(isnan, upper)) && throw(ArgumentError("bounds must not be NaN"))
        M = issparse(A) || issparse(C) ? SparseMatrixCSC{Float64, Int} : Matrix{Float64}
        A, C = convert(M, A), convert(M, C)
        finite_entries(A) && all(isfinite, b) && finite_entries(C) && all(isfinite, d) ||
            throw(ArgumentError("A, b, C and d must be finite; leave out a constraint instead of making it infinite"))
        # Bounds beyond 1e20 in magnitude are infinite, as HiGHS treats them; a finite bound of
        # 1e30 would otherwise be a row whose slack swamps the others in rounding
        if any(x -> isfinite(x) && abs(x) >= INFINITE_BOUND, lower) || any(x -> isfinite(x) && abs(x) >= INFINITE_BOUND, upper)
            lower = [abs(x) >= INFINITE_BOUND ? -Inf : x for x in lower]
            upper = [abs(x) >= INFINITE_BOUND ? Inf : x for x in upper]
        end
        all(lower .<= upper) || throw(ArgumentError("lower bounds must not exceed upper bounds"))
        size(A) == (length(b), n) ||
            throw(DimensionMismatch("A must be $(length(b))×$n to match b and the bounds, got $(size(A))"))
        size(C) == (length(d), n) ||
            throw(DimensionMismatch("C must be $(length(d))×$n to match d and the bounds, got $(size(C))"))
        return new{M}(lower, upper, A, b, C, d, row_norms(A), row_norms(C))
    end
end

finite_entries(A::SparseMatrixCSC) = all(isfinite, nonzeros(A))
finite_entries(A) = all(isfinite, A)

# `P` with dense constraint matrices, for the code that works on dense rows, and with sparse
# ones, for `sparse_warmup`
dense(P::Polytope{Matrix{Float64}}) = P
dense(P::Polytope) = Polytope(P.lower, P.upper, Matrix(P.A), P.b, Matrix(P.C), P.d)::Polytope{Matrix{Float64}}
sparse_matrices(P::Polytope{SparseMatrixCSC{Float64, Int}}) = P
sparse_matrices(P::Polytope) =
    Polytope(P.lower, P.upper, sparse(P.A), P.b, sparse(P.C), P.d)::Polytope{SparseMatrixCSC{Float64, Int}}

function Polytope(
        lower::AbstractVector{<:Real}, upper::AbstractVector{<:Real};
        A::AbstractMatrix{<:Real} = zeros(0, length(lower)), b::AbstractVector{<:Real} = zeros(0),
        C::AbstractMatrix{<:Real} = zeros(0, length(lower)), d::AbstractVector{<:Real} = zeros(0),
    )
    return Polytope(lower, upper, A, b, C, d)
end

nvars(P::Polytope) = length(P.lower)

function Base.show(io::IO, P::Polytope)
    print(io, "Polytope in ", nvars(P), " variables with ", length(P.b), " inequalities and ")
    print(io, length(P.d), " equalities")
    return
end

"""
    least_distance(P::Polytope, x0 = zeros(nvars(P)); optimizer = HiGHS.Optimizer)

The point of `P` closest to `x0` in Euclidean distance, from one quadratic program. With the
default `x0 = 0` it is the point of smallest norm, the "parsimonious" solution that
`limSolve::ldei` gives for linear inverse models and that LIM studies report next to
sampled ranges. Throws when `P` is empty.

# Examples
```jldoctest
julia> round.(least_distance(Polytope(zeros(2), ones(2); C = [1.0 1.0], d = [1.0])); digits = 6)
2-element Vector{Float64}:
 0.5
 0.5
```
"""
function least_distance(P::Polytope, x0::AbstractVector{<:Real} = zeros(nvars(P)); optimizer = HiGHS.Optimizer)
    length(x0) == nvars(P) || throw(DimensionMismatch("x0 has length $(length(x0)), P has $(nvars(P)) variables"))
    all(isfinite, x0) || throw(ArgumentError("x0 must be finite"))
    model, x, _ = lp_model(P, optimizer)
    r = x .- x0
    @objective(model, MIN_SENSE, r' * r)
    solve!(model)
    check_feasible(model)
    p = value.(x)
    # The solver's tolerance, as for the points of linear programs in `warmup`
    violation = constraint_violation(P, p)
    violation <= LP_CHECK_TOL ||
        error("the quadratic program returned a point that violates the polytope by $violation")
    return clamp.(p, P.lower, P.upper)
end

"""
    isfeasible(P::Polytope, x; atol = 1e-8)

Whether `x` satisfies every constraint of `P` to within `atol`, a distance in units of `x`:
an inequality or equality row is divided by its norm first. `x in P` uses the default
tolerance.
"""
function isfeasible(P::Polytope, x::AbstractVector{<:Real}; atol::Real = 1.0e-8)
    length(x) == nvars(P) || throw(DimensionMismatch("x has length $(length(x)), P has $(nvars(P)) variables"))
    all(P.lower .- atol .<= x .<= P.upper .+ atol) || return false
    A, b = unit_rows(P.A, P.b, P.anorms)
    all(A * x .<= b .+ atol) || return false
    C, d = unit_rows(P.C, P.d, P.cnorms)
    return all(abs.(C * x .- d) .<= atol)
end

# The rows of `M` and the entries of `v` divided by the norms `r` of the rows, so that
# residuals and solver tolerances are distances in units of `x`; zero rows are kept
function unit_rows(M, v, r = row_norms(M))
    r = replace(r, 0.0 => 1.0)
    return divide_rows(M, r), v ./ r
end

# `M ./ r` and `M ./ c'`. Broadcasting a sparse matrix with a dense vector stores every
# entry, so the sparse methods divide the stored entries in place of a copy.
divide_rows(M, r) = M ./ r
divide_columns(M, c) = M ./ c'

function divide_rows(M::SparseMatrixCSC, r)
    D = copy(M)
    vals, rows = nonzeros(D), rowvals(D)
    for k in eachindex(vals)
        vals[k] /= r[rows[k]]
    end
    return D
end

function divide_columns(M::SparseMatrixCSC, c)
    D = copy(M)
    vals = nonzeros(D)
    for j in axes(D, 2), k in nzrange(D, j)
        vals[k] /= c[j]
    end
    return D
end

# The Euclidean norm of each row of `M`, summed down the columns as `M` is stored
row_norms(M) = sqrt.(vec(sum(abs2, M; dims = 2)))

Base.in(x::AbstractVector{<:Real}, P::Polytope) = isfeasible(P, x)

# The largest amount by which `x` violates a bound, an inequality or an equality of `P`, with
# inequalities and equalities measured in units of `x` (divided by the norm of their row)
function constraint_violation(P::Polytope, x)
    v = 0.0
    for i in eachindex(x)
        v = max(v, P.lower[i] - x[i], x[i] - P.upper[i])
    end
    # One matrix-vector product per block; reading rows of the column-major `A` took 17.6 ms
    # at 1500 × 3160, against 1.1 ms for the product
    if !isempty(P.b)
        y = P.A * x
        for i in eachindex(y)
            r = P.anorms[i]
            v = max(v, r > 0 ? (y[i] - P.b[i]) / r : -P.b[i])
        end
    end
    if !isempty(P.d)
        y = P.C * x
        for i in eachindex(y)
            r = P.cnorms[i]
            v = max(v, r > 0 ? abs(y[i] - P.d[i]) / r : abs(P.d[i]))
        end
    end
    return v
end

# Bounds at or beyond this magnitude are infinite, as for HiGHS
const INFINITE_BOUND = 1.0e20

# A silent JuMP model. For HiGHS the primal and dual feasibility tolerances are tightened to
# 1e-9, as PolyRound and hops do for Gurobi (hops, GurobiEnvironmentSingleton.cpp, commit
# b62592e, MIT), so that solver error does not pass for a direction in which the polytope
# has width above the `atol` of `warmup`. MathOptInterface has no solver-independent
# feasibility tolerance, so other solvers get a warning, once, to set theirs. Each solve
# stops after 600 s, PolyRound's limit (default_settings.py), unless the user set a limit,
# through the solver-independent `TimeLimitSec`.
function lp(optimizer)
    model = Model(optimizer)
    set_silent(model)
    name = solver_name(model)
    if name == "HiGHS"
        set_attribute(model, "primal_feasibility_tolerance", LP_TOL)
        set_attribute(model, "dual_feasibility_tolerance", LP_TOL)
    else
        @warn "warmup: the feasibility tolerances of $name are left at its defaults; set them to 1e-9 with optimizer_with_attributes, as warmup does for HiGHS, as a coarser tolerance can pass solver error for width below atol" maxlog = 1
    end
    time_limit_sec(model) === nothing && set_time_limit_sec(model, LP_TIME_LIMIT)
    return model
end

const LP_TOL = 1.0e-9
const LP_TIME_LIMIT = 600.0

# HiGHS solves these programs by its serial dual simplex (`simplex_strategy = 1`, with
# `parallel = "choose"`), so warmups on many Julia threads do not compete for solver threads.
#
# Solve `model`, and for HiGHS solve again in two cases:
#
# - Presolve can stop with INFEASIBLE_OR_UNBOUNDED on a degenerate program that is neither;
#   hops solves again without presolve (LinearProgramGurobiImpl.cpp:96-100, commit b62592e,
#   MIT), as here.
# - The dual simplex can stop with OPTIMAL at a point it does not certify feasible: the
#   solution of the scaled program violates the unscaled constraints by more than the
#   feasibility tolerance. On the implicit-equality program of #150 (167 × 101) the
#   violation was 1.7e-9 against the tolerance of 1e-9, and every check of the status then
#   raised an error; the primal simplex, started cold, certified the same optimum with a
#   violation of 3.4e-11, so the program is solved again by it.
function solve!(model)
    optimize!(model)
    solver_name(model) == "HiGHS" || return model
    if termination_status(model) == INFEASIBLE_OR_UNBOUNDED
        with_attributes!(optimize!, model, "presolve" => "off")
    end
    if uncertified(model)
        # From the dual simplex's final basis the primal simplex stops at once at the same
        # point, so the solve starts cold
        HiGHS.Highs_clearSolver(unsafe_backend(model))
        with_attributes!(optimize!, model, "solver" => "simplex", "simplex_strategy" => PRIMAL_SIMPLEX)
    end
    return model
end

# HiGHS's `simplex_strategy` for the primal simplex
const PRIMAL_SIMPLEX = 4

# Whether the solver stopped at an optimum without a primal point it certifies feasible
uncertified(model) = termination_status(model) == OPTIMAL && primal_status(model) != FEASIBLE_POINT

# Call `f(model)` with the solver attributes `settings`, then restore their previous values.
# They are set on the backend: JuMP's `set_attribute` marks the model modified, and after a
# solve that resets its status to OPTIMIZE_NOT_CALLED, which lost the result of the
# presolve retry when it restored `presolve` that way. HiGHS keeps its solution when an
# option changes.
function with_attributes!(f, model, settings::Pair...)
    previous = [name => get_attribute(model, name) for (name, _) in settings]
    set_raw!(model, name, value) = MOI.set(backend(model), MOI.RawOptimizerAttribute(name), value)
    for (name, value) in settings
        set_raw!(model, name, value)
    end
    try
        return f(model)
    finally
        for (name, value) in previous
            set_raw!(model, name, value)
        end
    end
end

# A JuMP model with the constraints of `P` and no objective, its variables and the rows of
# `A * x .<= b`. Constraints are built from the nonzero coefficients, as the matrices of food
# web problems are mostly zeros, and from rows of unit norm, so that the solver's feasibility
# tolerance is a distance in `x` (PolyRound normalizes its rows too).
function lp_model(P::Polytope, optimizer)
    model = lp(optimizer)
    n = nvars(P)
    A, b = unit_rows(P.A, P.b, P.anorms)
    C, d = unit_rows(P.C, P.d, P.cnorms)
    x = @variable(model, [1:n])
    for i in 1:n
        isfinite(P.lower[i]) && set_lower_bound(x[i], P.lower[i])
        isfinite(P.upper[i]) && set_upper_bound(x[i], P.upper[i])
    end
    rows = map(row_expressions(A, x), b) do e, bi
        @constraint(model, e <= bi)
    end
    for (e, di) in zip(row_expressions(C, x), d)
        @constraint(model, e == di)
    end
    return model, x, rows
end

"""
    isempty(P::Polytope; optimizer = HiGHS.Optimizer)

Whether `P` has no points, decided by a linear program.
"""
function Base.isempty(P::Polytope; optimizer = HiGHS.Optimizer)
    model, _ = lp_model(first(scaled_polytope(P)), optimizer)
    solve!(model)
    is_solved_and_feasible(model) && return false
    # With no objective the problem cannot be unbounded, so either status means infeasible
    infeasible(model) && return true
    return lp_error(model, "feasibility")
end

# `Σ aⱼ xⱼ` over the nonzero `aⱼ`, as a JuMP expression in the variables `x`; the matrices
# of food web problems are mostly zeros. Built in place: `sum` copies the expression at every
# term, which took 91 ms against 0.1 ms for 4000 terms (#161).
function linear_expression(a, x)
    e = AffExpr(0.0)
    for j in eachindex(a, x)
        a[j] != 0 && add_to_expression!(e, a[j], x[j])
    end
    return e
end

# The rows of `A` as expressions in `x`; a sparse `A` is transposed once, so that each row
# costs its nonzeros
row_expressions(A, x) = [linear_expression(view(A, i, :), x) for i in axes(A, 1)]

function row_expressions(A::SparseMatrixCSC, x)
    At = sparse(A')
    vals, rows = nonzeros(At), rowvals(At)
    return map(axes(At, 2)) do i
        e = AffExpr(0.0)
        for k in nzrange(At, i)
            vals[k] != 0 && add_to_expression!(e, vals[k], x[rows[k]])
        end
        e
    end
end

# Whether a linear program stopped because it is infeasible. Presolve may report
# INFEASIBLE_OR_UNBOUNDED for a program with no objective, which cannot be unbounded.
infeasible(model) = termination_status(model) in (INFEASIBLE, INFEASIBLE_OR_UNBOUNDED)

# Whether a linear program stopped because its objective is unbounded
unbounded(model) = termination_status(model) in (DUAL_INFEASIBLE, INFEASIBLE_OR_UNBOUNDED)

# Raise an error naming the status of a linear program that stopped for another reason
lp_error(model, what) = error("the $what linear program stopped with status $(termination_status(model))")

# The rows of the `n × n` identity for the coordinates `idx`, without building the identity
function coordinate_rows(idx, n)
    E = zeros(length(idx), n)
    for (r, i) in enumerate(idx)
        E[r, i] = 1.0
    end
    return E
end

# Adapted from PolytopeSamplerMatlab, code/prepare/gmscale.m (commit f85505c, GPL-3.0;
# Michael Saunders, Systems Optimization Laboratory, Stanford University, after a routine
# of Robert Fourer, 1979): geometric-mean scaling. Returns column scales `c` and row scales
# `r`, powers of 2, such that the entries of `R⁻¹ A C⁻¹` are near 1. Each pass divides every
# row and then every column by the geometric mean of its largest and smallest nonzero
# magnitudes, with the smallest raised to at least `damp` times the largest, until the
# largest ratio within a column improves by less than the factor `scltol`; a final pass makes
# the largest entry of each column 1.
function gmscale(A::AbstractMatrix; scltol::Real = 0.9, maxpass::Integer = 10, damp::Real = 1.0e-4)
    m, n = size(A)
    A = abs.(A)
    pow2(x) = exp2(ceil(log2(x)))
    # the largest and smallest nonzero magnitude of each column (dims = 1) or row (dims = 2)
    extremes(S, dims) = (
        vec(maximum(S; dims, init = 0.0)),
        vec(minimum(s -> s == 0 ? Inf : s, S; dims, init = Inf)),
    )
    aratio = 1.0e50
    rscale = ones(m)
    cscale = ones(n)
    for npass in 0:maxpass
        cmax, cmin = extremes(divide_rows(A, rscale), 1)
        cmin[isinf.(cmin)] .= 0
        sratio = maximum((cmax[j] / (cmin[j] + eps()) for j in 1:n if cmax[j] > 0); init = 1.0)
        npass > 0 && (cscale = sqrt.(max.(cmin, damp .* cmax) .* cmax))
        (npass >= 2 && sratio >= aratio * scltol) && break
        npass == maxpass && break
        aratio = sratio
        cscale[cscale .== 0] .= 1
        cscale = pow2.(cscale)
        rmax, rmin = extremes(divide_columns(A, cscale), 2)
        rmin[isinf.(rmin)] .= 0
        rscale = sqrt.(max.(rmin, damp .* rmax) .* rmax)
        rscale[rscale .== 0] .= 1
        rscale = pow2.(rscale)
    end
    cscale = vec(maximum(divide_rows(A, rscale); dims = 1, init = 0.0))
    cscale[cscale .== 0] .= 1
    return pow2.(cscale), rscale
end

# `P` in the variables `x̄ = c .* x`, with `c` from the geometric-mean scaling of its
# constraint matrix `[A; C]`, and `c`. Linear programs and rounding are solved on the scaled
# polytope, as PolytopeSamplerMatlab rescales before its preprocessing (Polytope.m, rescale):
# on food web polytopes whose coefficients span six orders of magnitude, HiGHS reported
# optimal points that violated bounds by 0.59 and maximum-volume ellipsoids failed without
# it (#83). The scales are powers of 2, so mapping back is exact.
function scaled_polytope(P::Polytope)
    M = [P.A; P.C]
    c = isempty(M) ? ones(nvars(P)) : first(gmscale(M))
    return Polytope(P.lower .* c, P.upper .* c, divide_columns(P.A, c), P.b, divide_columns(P.C, c), P.d), c
end
