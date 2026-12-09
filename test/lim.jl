using LinearAlgebra: rank
using PolytopeSamplers: PolytopeSamplers, BilliardWalk, LIM, Polytope, isfeasible, ranges, sample, warmup
using Random: Xoshiro

# LIM_SETUP: the matrices LIM::Setup builds from lim_example.txt (test/fixtures/make_lim.R)
include(joinpath(@__DIR__, "fixtures", "lim_example_setup.jl"))

const LIM_EXAMPLE = joinpath(@__DIR__, "fixtures", "lim_example.txt")

# A flow network of two components and an external, with the statements `body` added
lim_text(body) = """
    ## STOCKS
    A
    B
    ## END STOCKS
    ## EXTERNALS
    X
    ## END EXTERNALS
    ## FLOWS
    f: X -> A
    g: A -> B
    h: B -> X
    ## END FLOWS
    """ * body
lim_read(text) = LIM.read(IOBuffer(text))

@testset "LIM" begin
    m = LIM.read(LIM_EXAMPLE)
    n = LIM.nflows(m)

    @testset "matrices match LIM::Setup" begin
        @test m.flows == LIM_SETUP.flows
        @test uppercase.(m.components) == LIM_SETUP.components
        @test m.externals == LIM_SETUP.externals
        @test first.(m.parameters) == LIM_SETUP.parameters
        @test last.(m.parameters) ≈ LIM_SETUP.parameter_values
        @test first.(m.variables) == LIM_SETUP.variables
        @test m.E == LIM_SETUP.E
        @test m.F == LIM_SETUP.F
        @test m.G ≈ LIM_SETUP.G atol = 1.0e-15
        @test m.H ≈ LIM_SETUP.H atol = 1.0e-15
        @test m.lower == zeros(n)
        @test length(m.equations) == length(m.F)
        @test length(m.inequalities) == length(m.H)
        @test length(m.equation_lines) == length(m.F)
        @test length(m.inequality_lines) == length(m.H)
    end

    @testset "source lines" begin
        file = readlines(LIM_EXAMPLE)
        nc = length(m.components)
        @test all(iszero, m.equation_lines[1:nc])
        # Each row's line holds its statement, and the source text names that line
        for (lines, sources) in ((m.equation_lines[(nc + 1):end], m.equations[(nc + 1):end]), (m.inequality_lines, m.inequalities))
            @test issorted(lines)
            for (l, src) in zip(lines, sources)
                @test startswith(src, "line $l: ")
                @test occursin(strip(first(split(file[l], '!'))), src)
            end
        end
        @test sprint(show, m) == "LIM.Model(lim_example.txt: 5 components, 15 flows, 6 equalities, 15 inequalities)"
    end

    @testset "reading a stream" begin
        m2 = open(io -> LIM.read(io; source = "example"), LIM_EXAMPLE)
        @test m2.E == m.E && m2.G == m.G && m2.H == m.H
        @test m2.source == "example"
    end

    @testset "polytope" begin
        P = Polytope(m)
        @test P.C == m.E && P.d == m.F
        @test P.A == -m.G && P.b == -m.H
        @test all(iszero, P.lower) && all(==(Inf), P.upper)
        # `FishResp = 0.5 * FishIn` among the inequalities is an equality that warmup finds
        w = warmup(Xoshiro(1), P)
        pair = m.G[7:8, :]
        @test pair[1, :] == -pair[2, :] && m.H[7] == m.H[8] == 0
        @test PolytopeSamplers.dimension(w) == size(w.transform, 2) == n - rank([m.E; pair[1:1, :]])
        X = sample(Xoshiro(2), w, BilliardWalk(), 200)
        @test all(isfeasible(P, x; atol = 1.0e-7) for x in eachcol(X))
        @test X[m.flows .== "FishResp", :] ≈ 0.5 .* X[m.flows .== "Zoo->Fish", :] atol = 1.0e-8
        # Without the pair, FishResp is free again
        rows = setdiff(eachindex(m.H), 7:8)
        Q = Polytope(m; inequalities = rows)
        @test Q.A == -m.G[rows, :] && Q.b == -m.H[rows]
        @test Q.C == m.E && Q.d == m.F
        @test PolytopeSamplers.dimension(warmup(Xoshiro(1), Q)) == n - rank(m.E)
        @test isempty(Polytope(m; inequalities = Int[]).b)
    end

    @testset "variables" begin
        x = collect(1.0:n)
        flow(name) = x[findfirst(==(name), m.flows)]
        zooin = flow("PhyToZoo") + flow("BacToZoo")
        @test LIM.variable(m, "ZooIn", x) == zooin
        @test LIM.variable(m, "zooprod", x) ≈ 0.6 * zooin - flow("ZooResp")
        @test LIM.variable(m, "FishIn", x) == flow("Zoo->Fish")
        X = [x 2x]
        @test LIM.variable(m, "NPP", X) ≈ [1, 2] .* (flow("GPP") - flow("PhyResp"))
        @test_throws ArgumentError LIM.variable(m, "Missing", x)
        @test_throws DimensionMismatch LIM.variable(m, "NPP", x[1:3])
    end

    @testset "variable ranges (#171)" begin
        r = LIM.variable_ranges(m)
        @test r.names == first.(m.variables)
        # FishIn is the single flow Zoo->Fish, whose range is its coordinate range
        P = Polytope(m)
        lo, hi = ranges(P)
        j = findfirst(==("Zoo->Fish"), m.flows)
        i = findfirst(==("FishIn"), r.names)
        @test r.lower[i] ≈ lo[j] atol = 1.0e-7
        @test r.upper[i] ≈ hi[j] atol = 1.0e-7
        # Every variable stays in its range on samples, which come close to its ends
        X = sample(Xoshiro(1), warmup(Xoshiro(1), P), BilliardWalk(), 20_000)
        for (k, name) in enumerate(r.names)
            v = LIM.variable(m, name, X)
            @test r.lower[k] - 1.0e-7 <= minimum(v) && maximum(v) <= r.upper[k] + 1.0e-7
        end
        # Without its inequalities the model is unbounded, and the ranges say so
        @test_throws ArgumentError LIM.variable_ranges(m; inequalities = Int[])
    end

    @testset "LIM's reading rules" begin
        # A range among the inequalities: `hi * b - a ≥ 0` first
        r = lim_read(lim_text("## INEQUALITIES\ng = [0.2, 0.5] * f + h\n## END INEQUALITIES\n"))
        @test r.G == [0.5 -1 1; -0.2 1 -1]
        @test r.inequality_lines == [14, 14]
        # An equality among the inequalities gives two rows and no row of E
        r = lim_read(lim_text("## INEQUALITIES\ng = 0.5 * f\n## END INEQUALITIES\n"))
        @test r.G == [0.5 -1 0; -0.5 1 0] && size(r.E, 1) == 2
        # Case-insensitive names, unary minus, `<`, parameters and unnamed flows
        r = lim_read(
            """
            ## STOCKS
            A
            ## END STOCKS
            ## EXTERNALS
            X
            ## END EXTERNALS
            ## FLOWS
            X -> A
            out: A -> X
            ## END FLOWS
            ## PARAMETERS
            p = 2
            q = .5 * P - 3
            ## END PARAMETERS
            ## INEQUALITIES
            x->a > -q
            OUT < p * x->A
            ## END INEQUALITIES
            """
        )
        @test r.flows == ["X->A", "out"]
        @test r.G == [1 0; 2 -1]
        @test r.H == [2, 0]
        # An equality among the equalities: `(b - a) x = -const(b - a)`
        r = lim_read(lim_text("## EQUALITIES\nf = 3\n## END EQUALITIES\n"))
        @test r.E[end, :] == [-1, 0, 0] && r.F[end] == -3
    end

    @testset "input LIM rejects or misreads" begin
        bad = [
            "parentheses" => "## INEQUALITIES\nf > (1 + 2) * g\n## END INEQUALITIES\n",
            "division" => "## PARAMETERS\np = 1 / 4\n## END PARAMETERS\n",
            "exponent" => "## INEQUALITIES\nf > 1e-3\n## END INEQUALITIES\n",
            "minus after *" => "## INEQUALITIES\ng > 0.5 * -f\n## END INEQUALITIES\n",
            "range among equalities" => "## EQUALITIES\ng = [0.2, 0.5] * f\n## END EQUALITIES\n",
            "range on the left" => "## INEQUALITIES\n[0.2, 0.5] * f = g\n## END INEQUALITIES\n",
            "range with >" => "## INEQUALITIES\ng > [0.2, 0.5] * f\n## END INEQUALITIES\n",
            "=<" => "## INEQUALITIES\nf =< 1\n## END INEQUALITIES\n",
            "nonlinear" => "## INEQUALITIES\nf * g > 1\n## END INEQUALITIES\n",
            "unknown name" => "## INEQUALITIES\nk > 1\n## END INEQUALITIES\n",
            "inequality among equalities" => "## EQUALITIES\nf > 1\n## END EQUALITIES\n",
            "parameter of flows" => "## PARAMETERS\np = f\n## END PARAMETERS\n",
            "repeated section" => "## INEQUALITIES\nf > 1\n## END INEQUALITIES\n## INEQUALITIES\ng > 1\n## END INEQUALITIES\n",
            "unclosed section" => "## INEQUALITIES\nf > 1\n",
            "rates" => "## RATES\nA = 1\n## END RATES\n",
            "unknown section" => "## WIDGETS\n## END WIDGETS\n",
        ]
        for (what, body) in bad
            @test_throws LIM.FormatError lim_read(lim_text(body))
        end
        @test_throws LIM.FormatError lim_read("## STOCKS\nA\n## END STOCKS\n## FLOWS\nf: A -> B\n## END FLOWS\n")
        @test_throws LIM.FormatError lim_read("## STOCKS\nA\n## END STOCKS\n## EXTERNALS\nX\n## END EXTERNALS\n## FLOWS\nf: A <- X\n## END FLOWS\n")
        @test_throws LIM.FormatError lim_read("A\n")
        e = try
            lim_read(lim_text("## INEQUALITIES\nf > 1\ng > 0.5 * -f\n## END INEQUALITIES\n"))
        catch e
            e
        end
        @test e isa LIM.FormatError && e.line == 15 && e.source == "input"
        @test occursin("input:15", sprint(showerror, e))
    end
end
