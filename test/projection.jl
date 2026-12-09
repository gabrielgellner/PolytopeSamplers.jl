using LinearAlgebra: dot
using PolytopeSamplers: PolytopeSamplers, BilliardWalk, LIM, Polytope, projection, ranges, sample, warmup
using Random: Xoshiro

# Twice the signed area of the polygon with vertices the columns of V
signed_area(V) = sum(V[1, i] * V[2, mod1(i + 1, size(V, 2))] - V[1, mod1(i + 1, size(V, 2))] * V[2, i] for i in axes(V, 2))
# Whether V has the vertices of W, in any cyclic order
same_vertices(V, W; atol = 1.0e-7) =
    size(V) == size(W) && all(any(isapprox(V[:, i], w; atol) for i in axes(V, 2)) for w in eachcol(W))

@testset "projection" begin
    @testset "known polygons" begin
        square = Polytope(zeros(2), ones(2))
        V = projection(square, [1.0 0.0; 0.0 1.0])
        @test same_vertices(V, [1.0 1.0 0.0 0.0; 0.0 1.0 1.0 0.0])
        @test signed_area(V) ≈ 2.0
        # A cube seen along a diagonal of one face is a rectangle
        cube = Polytope(zeros(3), ones(3))
        V = projection(cube, [1.0 1.0 0.0; 0.0 0.0 1.0])
        @test same_vertices(V, [0.0 2.0 2.0 0.0; 0.0 0.0 1.0 1.0])
        # A cube seen along its main diagonal is a hexagon
        u, v = [1.0, -1.0, 0.0] ./ sqrt(2), [1.0, 1.0, -2.0] ./ sqrt(6)
        V = projection(cube, [u v]')
        @test size(V, 2) == 6 && signed_area(V) > 0
        # The simplex: none of the axis extremes is the vertex at (0, 0)
        simplex = Polytope(zeros(3), ones(3); A = ones(1, 3), b = [1.0])
        V = projection(simplex, [1.0 0.0 0.0; 0.0 1.0 0.0])
        @test same_vertices(V, [1.0 0.0 0.0; 0.0 1.0 0.0])
        @test signed_area(V) > 0
    end

    @testset "degenerate projections" begin
        # On the diagonal of the square: a segment
        P = Polytope(zeros(2), ones(2); C = [1.0 -1.0], d = [0.0])
        @test same_vertices(projection(P, [1.0 0.0; 0.0 1.0]), [0.0 1.0; 0.0 1.0])
        # Rows that see one coordinate twice: a segment
        @test same_vertices(projection(Polytope(zeros(2), ones(2)), [1.0 0.0; 2.0 0.0]), [0.0 1.0; 0.0 2.0])
        # A fixed point
        Q = Polytope([0.5, 0.25], [0.5, 0.25])
        @test projection(Q, [1.0 0.0; 0.0 1.0]) ≈ reshape([0.5, 0.25], 2, 1)
    end

    @testset "agrees with ranges and support values" begin
        rng = Xoshiro(3)
        n = 8
        P = Polytope(-ones(n), ones(n); A = randn(rng, 12, n), b = rand(rng, 12) .+ 0.5, C = randn(rng, 2, n), d = zeros(2))
        A = randn(rng, 2, n)
        V = projection(P, A)
        @test signed_area(V) > 0
        lo, hi = ranges(P, A)
        @test vec(minimum(V; dims = 2)) ≈ lo atol = 1.0e-7
        @test vec(maximum(V; dims = 2)) ≈ hi atol = 1.0e-7
        # The polygon's support value along any direction is the polytope's
        for θ in range(0, 2π; length = 25)
            u = [cos(θ), sin(θ)]
            @test maximum(dot(u, v) for v in eachcol(V)) ≈ ranges(P, vec(u' * A))[2] atol = 1.0e-7
        end
        # Samples lie inside, and the warmup method gives the same polygon
        w = warmup(Xoshiro(1), P)
        X = A * sample(Xoshiro(2), w, BilliardWalk(), 2000)
        k = size(V, 2)
        inside(x) = all(
            (V[1, mod1(i + 1, k)] - V[1, i]) * (x[2] - V[2, i]) - (V[2, mod1(i + 1, k)] - V[2, i]) * (x[1] - V[1, i]) >= -1.0e-8
                for i in 1:k
        )
        @test all(inside, eachcol(X))
        @test same_vertices(projection(w, A), V; atol = 1.0e-6)
    end

    @testset "errors" begin
        P = Polytope(zeros(3), ones(3))
        @test_throws ArgumentError projection(P, ones(3, 3))
        @test_throws DimensionMismatch projection(P, ones(2, 2))
        @test_throws ArgumentError projection(P, [Inf 0.0 0.0; 0.0 1.0 0.0])
        @test_throws ArgumentError projection(Polytope(zeros(2), fill(Inf, 2)), [1.0 0.0; 0.0 1.0])
        @test_throws ArgumentError projection(Polytope(zeros(2), ones(2); A = [1.0 1.0], b = [-1.0]), [1.0 0.0; 0.0 1.0])
    end

    @testset "LIM variables" begin
        m = LIM.read(joinpath(@__DIR__, "fixtures", "lim_example.txt"))
        names = first.(m.variables)
        A, c = LIM.variable_matrix(m)
        x = collect(1.0:LIM.nflows(m))
        @test A * x .+ c ≈ [LIM.variable(m, name, x) for name in names]
        B, d = LIM.variable_matrix(m, [lowercase(names[2]), names[1]])
        @test B == A[[2, 1], :] && d == c[[2, 1]]
        @test_throws ArgumentError LIM.variable_matrix(m, ["Missing"])
        # The plane of two variables, as in the docstring
        V = projection(Polytope(m), A[1:2, :]) .+ c[1:2]
        r = LIM.variable_ranges(m)
        @test vec(minimum(V; dims = 2)) ≈ r.lower[1:2] atol = 1.0e-7
        @test vec(maximum(V; dims = 2)) ≈ r.upper[1:2] atol = 1.0e-7
    end
end
