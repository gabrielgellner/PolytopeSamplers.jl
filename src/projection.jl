"""
    projection(P::Polytope, A; rtol = 1.0e-7, optimizer = HiGHS.Optimizer)
    projection(w::Warmup, A; rtol = 1.0e-7)

The exact image of the polytope under `x ↦ A * x` for a matrix `A` of two rows: the convex
polygon of the pairs `(A[1, :] ⋅ x, A[2, :] ⋅ x)` that the polytope can take, as a `2 × k`
matrix of its vertices in counterclockwise order. A polygon that has collapsed to a segment
has two columns, and a single point has one.

Samples show where most of the polytope's volume projects. This is how far it reaches: in
high dimension uniform samples stay well inside the extremes, so the hull of the samples
can be much smaller than the projection, as with [`ranges`](@ref) for one quantity at a time.

The vertices come from linear programs, about two per vertex. The extremes along the four
axis directions give a first polygon, inside the projection. For each edge, the program that
maximizes along the edge's outward normal either finds a point beyond the edge, which
becomes a vertex, or shows that the edge is an edge of the projection. Every vertex is found
this way, so the result is exact up to the solver's tolerance. A point counts as beyond an
edge when it lies more than `rtol` times the polygon's extent outside it, and vertices
closer than that to the line through their neighbors are dropped.

# Examples
```jldoctest
julia> P = Polytope(zeros(3), ones(3); A = [1.0 1.0 1.0], b = [1.0]);

julia> projection(P, [1.0 0.0 0.0; 0.0 1.0 0.0])
2×3 Matrix{Float64}:
 1.0  0.0  0.0
 0.0  1.0  0.0
```
"""
function projection(P::Polytope, A::AbstractMatrix{<:Real}; rtol::Real = 1.0e-7, optimizer = HiGHS.Optimizer)
    size(A, 1) == 2 || throw(ArgumentError("A must have two rows, not $(size(A, 1))"))
    size(A, 2) == nvars(P) ||
        throw(DimensionMismatch("A has $(size(A, 2)) columns, the polytope has $(nvars(P)) variables"))
    all(isfinite, A) || throw(ArgumentError("A must be finite"))
    # In the scaled variables `y = c .* x` of `warmup`, `A * x` is `(A ./ c') * y`
    S, c = scaled_polytope(P)
    B = A ./ permutedims(c)
    s = LPState(S, optimizer)
    solve!(s.model)
    check_feasible(s.model)
    # The point of the projection farthest along the direction `u`
    function extreme(u)
        r = u[1] .* view(B, 1, :) .+ u[2] .* view(B, 2, :)
        what = "the extreme point of the projection along $u"
        y = checked_point(extreme_point!(s, S, optimizer, MAX_SENSE, y -> linear_expression(r, y)), what)
        return B * y
    end

    # Along +x, +y, -x and -y: counterclockwise
    V = [extreme(u) for u in ([1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0])]
    lo, hi = minimum(stack(V); dims = 2), maximum(stack(V); dims = 2)
    tol = rtol * max(maximum(hi .- lo), maximum(abs, [lo; hi]), 1.0)
    unique_cyclic!(V, tol)
    i = 1
    while length(V) > 1 && i <= length(V)
        p, q = V[i], V[mod1(i + 1, length(V))]
        e = q .- p
        u = [e[2], -e[1]] ./ hypot(e[1], e[2])
        v = extreme(u)
        if dot(u, v .- p) > tol
            insert!(V, i + 1, v)
        else
            i += 1
        end
    end
    drop_collinear!(V, tol)
    return stack(V)
end

projection(w::Warmup, A::AbstractMatrix{<:Real}; rtol::Real = 1.0e-7) =
    projection(check_bounded(w, "projection").polytope, A; rtol, optimizer = w.cache.optimizer)

# Remove each point within `tol` of the point before it, cyclically
function unique_cyclic!(V, tol)
    i = 1
    while length(V) > 1 && i <= length(V)
        j = mod1(i + 1, length(V))
        maximum(abs, V[j] .- V[i]) <= tol ? deleteat!(V, j) : (i += 1)
    end
    return V
end

# Remove the vertices within `tol` of the line through their neighbors, and duplicates
function drop_collinear!(V, tol)
    unique_cyclic!(V, tol)
    i = 1
    while length(V) > 2 && i <= length(V)
        a, b, c = V[mod1(i - 1, length(V))], V[i], V[mod1(i + 1, length(V))]
        d = c .- a
        # The distance of `b` from the line through `a` and `c`
        dist = abs(d[1] * (b[2] - a[2]) - d[2] * (b[1] - a[1])) / hypot(d[1], d[2])
        dist <= tol ? deleteat!(V, i) : (i += 1)
    end
    return V
end
