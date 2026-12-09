"""
    LIM

Linear inverse models (van Oevelen et al. 2010) in the text format of the R package LIM,
the input of `LIM::Setup` and `limSolve::xsample`. [`LIM.read`](@ref) reads a file into a
[`LIM.Model`](@ref), which holds limSolve's matrices `E x = F` and `G x ≥ H` for flows
`x ≥ 0`; `Polytope(m)` gives the same polytope for the samplers here, and
[`LIM.variable`](@ref) evaluates a variable of the file at sampled flows.

The names are public and not exported: write `LIM.read(path)`.

```julia
m = LIM.read("foodweb.txt")
w = warmup(Polytope(m))
r = sample_until_converged(w)
production = LIM.variable(m, "ZooProd", reduce(hcat, r.chains))
```
"""
module LIM

using ..PolytopeSamplers: PolytopeSamplers, Polytope
using LinearAlgebra: dot

public FormatError, Model, nflows, read, variable, variable_matrix, variable_ranges

# The reader follows the behaviour of LIM 1.4.7.2's `Setup`, checked file by file against it
# (test/fixtures/make_lim.R); no LIM code is used. LIM reads:
#
# - `!` to the end of a line as a comment, and a line starting with `#` as a section
#   header (`## FLOWS`, `## END FLOWS`), matched by the first four letters of its name.
# - Names case-insensitively.
# - Flows as `name: from -> to`, or `from -> to`, named `from->to`.
# - Expressions as sums of products of numbers, names and ranges `[lo, hi]`, with a leading
#   minus; it has no parentheses, division or exponents.
# - `a = [lo, hi] * b + c` among the inequalities as `hi * b + c - a ≥ 0`, then
#   `a - lo * b - c ≥ 0`.
# - `a = b` among the inequalities as the two rows `b - a ≥ 0` and `a - b ≥ 0`.
# - `a > b` as `a - b ≥ 0`, and `a < b` as `b - a ≥ 0`.
# - `a = b` among the equalities as the row `(b - a) x = -const(b - a)` of `E`, after one
#   mass balance (inflows minus outflows) per component.
#
# LIM reads `a * -b` as `a - b`, so the reader rejects a minus after `*`.

"""
    LIM.Model

A linear inverse model read by [`LIM.read`](@ref).

- `components`, `externals`: the compartments that balance and those that do not.
- `flows`, `from`, `to`: the name of each flow and the compartments it joins.
- `parameters`: each parameter's name and value, in file order.
- `variables`: each variable as a linear function of the flows, `name => (coefficients,
  constant)`.
- `E`, `F`, `equations`, `equation_lines`: the equalities `E * x .== F`, one mass balance
  per component first, with the source of each row and its line in the file (0 for the
  mass balances).
- `G`, `H`, `inequalities`, `inequality_lines`: the inequalities `G * x .>= H` with the
  source of each row and its line in the file. A range or an equality among the
  inequalities gives two rows with the same line.
- `lower`: zero for every flow. limSolve adds these bounds as rows of `G`; here they are
  bounds.

`E`, `F`, `G` and `H` match `LIM::Setup` row by row, except that `Setup` appends the
bounds `x .>= 0` to `G`.
"""
struct Model
    source::String
    components::Vector{String}
    externals::Vector{String}
    flows::Vector{String}
    from::Vector{String}
    to::Vector{String}
    parameters::Vector{Pair{String, Float64}}
    variables::Vector{Pair{String, Tuple{Vector{Float64}, Float64}}}
    E::Matrix{Float64}
    F::Vector{Float64}
    equations::Vector{String}
    equation_lines::Vector{Int}
    G::Matrix{Float64}
    H::Vector{Float64}
    inequalities::Vector{String}
    inequality_lines::Vector{Int}
    lower::Vector{Float64}
end

"""
    LIM.nflows(m::LIM.Model)

The number of flows of `m`, the dimension of its polytope.
"""
nflows(m::Model) = length(m.flows)

function Base.show(io::IO, m::Model)
    print(io, "LIM.Model(", basename(m.source), ": ", length(m.components), " components, ")
    print(io, nflows(m), " flows, ", length(m.F), " equalities, ", length(m.H), " inequalities)")
    return
end

"""
    LIM.FormatError(source, line, msg)

An error in a LIM input file at `line`.
"""
struct FormatError <: Exception
    source::String
    line::Int
    msg::String
end

Base.showerror(io::IO, e::FormatError) = print(io, "LIM.FormatError: ", e.source, ":", e.line, ": ", e.msg)

# The linear expression `constant + Σ coef[j] x[j]` in the flows `x`
struct Linear
    coef::Dict{Int, Float64}
    constant::Float64
end

Linear(c::Real) = Linear(Dict{Int, Float64}(), Float64(c))
isconstant(a::Linear) = all(iszero, values(a.coef))
Base.:+(a::Linear, b::Linear) = Linear(mergewith(+, a.coef, b.coef), a.constant + b.constant)
Base.:-(a::Linear) = Linear(Dict(k => -v for (k, v) in a.coef), -a.constant)
Base.:-(a::Linear, b::Linear) = a + (-b)
scale(a::Linear, s::Real) = Linear(Dict(k => s * v for (k, v) in a.coef), s * a.constant)

function coefficients(a::Linear, n::Integer)
    v = zeros(n)
    for (k, c) in a.coef
        v[k] = c
    end
    return v
end

const NAME = r"[A-Za-z_][A-Za-z0-9_.]*"
# A number, a name (an unnamed flow `from->to` included), or an operator
const TOKEN = r"(?<num>\d+\.?\d*|\.\d+)|(?<id>[A-Za-z_][A-Za-z0-9_.]*(?:\s*->\s*[A-Za-z_][A-Za-z0-9_.]*)?)|(?<op>>=|<=|[-+*,=<>\[\]])"

function tokenize(s::AbstractString)
    tokens = Tuple{Symbol, String}[]
    i = firstindex(s)
    while i <= lastindex(s)
        isspace(s[i]) && (i = nextind(s, i); continue)
        m = match(TOKEN, s, i)
        if m === nothing || m.offset != i
            c = s[i]
            c in "()/^" && throw(ArgumentError("LIM has no '$c'; write the expression as a sum of products"))
            throw(ArgumentError("unexpected character '$c'"))
        end
        kind = m[:num] !== nothing ? :num : m[:id] !== nothing ? :id : :op
        i += ncodeunits(m.match)
        # LIM reads `1e-3` as the number 1 and the name e
        kind == :num && i <= lastindex(s) && isletter(s[i]) &&
            throw(ArgumentError("LIM has no exponents; write $(m.match)$(s[i])… in full"))
        push!(tokens, (kind, kind == :id ? replace(m.match, r"\s" => "") : String(m.match)))
    end
    return tokens
end

# A recursive-descent evaluator of tokens to a `Linear`. `lookup` gives the value of a name;
# `pick` chooses the lower (`:lo`) or upper (`:hi`) end of each range `[lo, hi]`, and
# `ranged` records that a range was seen.
mutable struct ExprParser{L}
    const toks::Vector{Tuple{Symbol, String}}
    pos::Int
    const lookup::L
    const pick::Symbol
    ranged::Bool
end

peek(p::ExprParser) = p.pos <= length(p.toks) ? p.toks[p.pos] : (:eof, "")
function next!(p::ExprParser)
    t = peek(p)
    p.pos += 1
    return t
end
function expect!(p::ExprParser, op)
    t = next!(p)
    t == (:op, op) || throw(ArgumentError("expected '$op', found '$(t[2])'"))
    return
end

function parse_expr!(p::ExprParser)
    t = peek(p)
    neg = t == (:op, "-")
    (neg || t == (:op, "+")) && next!(p)
    v = parse_term!(p)
    neg && (v = -v)
    while peek(p) in ((:op, "+"), (:op, "-"))
        op = next!(p)[2]
        w = parse_term!(p)
        v = op == "+" ? v + w : v - w
    end
    return v
end

function parse_term!(p::ExprParser)
    v = parse_factor!(p)
    while peek(p) == (:op, "*")
        next!(p)
        peek(p) == (:op, "-") &&
            throw(ArgumentError("LIM reads `a * -b` as `a - b`; write `-a * b`"))
        w = parse_factor!(p)
        v = isconstant(v) ? scale(w, v.constant) :
            isconstant(w) ? scale(v, w.constant) :
            throw(ArgumentError("a product of two flow expressions is not linear"))
    end
    return v
end

function parse_factor!(p::ExprParser)
    kind, s = next!(p)
    if kind == :num
        return Linear(parse(Float64, s))
    elseif kind == :id
        return p.lookup(s)
    elseif (kind, s) == (:op, "[")
        lo = parse_expr!(p)
        expect!(p, ",")
        hi = parse_expr!(p)
        expect!(p, "]")
        isconstant(lo) && isconstant(hi) || throw(ArgumentError("the ends of a range must be constants"))
        lo.constant <= hi.constant || throw(ArgumentError("the range [$(lo.constant), $(hi.constant)] is empty"))
        p.ranged = true
        return p.pick == :lo ? lo : hi
    else
        throw(ArgumentError(kind == :eof ? "the expression ends early" : "unexpected '$s'"))
    end
end

# The value of `toks` with ranges at their `pick` end, and whether it had a range
function evaluate(toks, lookup; pick::Symbol = :lo)
    p = ExprParser(toks, 1, lookup, pick, false)
    v = parse_expr!(p)
    p.pos <= length(toks) && throw(ArgumentError("unexpected '$(toks[p.pos][2])'"))
    return v, p.ranged
end

# Sections by the first four letters of their names, as LIM matches them
const SECTIONS = Dict(
    "PARA" => :parameters, "STOC" => :components, "COMP" => :components,
    "EXTE" => :externals, "FLOW" => :flows, "VARI" => :variables,
    "EQUA" => :equalities, "CONS" => :inequalities, "INEQ" => :inequalities,
)
# Sections of LIM for models other than flow networks
const UNSUPPORTED = ("DECI", "STAT", "UNKN", "RATE", "MARK", "REAC", "COST", "MINI", "PROF", "MAXI")

# Split the tokens of `lhs rel rhs` at its one relation
function split_relation(toks)
    idx = findall(t -> t[1] == :op && t[2] in ("=", ">", "<", ">=", "<="), toks)
    length(idx) == 1 || throw(ArgumentError("expected one of =, >, <, >= or <=, found $(length(idx)) relations"))
    i = only(idx)
    return toks[1:(i - 1)], toks[i][2], toks[(i + 1):end]
end

"""
    LIM.read(path) -> LIM.Model
    LIM.read(io::IO; source = "input") -> LIM.Model

Read a linear inverse model in the text format of the R package LIM. The result holds the
matrices that `LIM::Setup` builds, row by row: one mass balance per component (inflows
minus outflows equal zero), then the equalities of the file, and the inequalities of the
file in order. Every flow is non-negative.

The sections read are parameters, stocks (or components), externals, flows, variables,
equalities and inequalities (or constraints). Names are case-insensitive. Expressions are
sums of products of numbers, names and ranges, as LIM reads them:

- `a = [lo, hi] * b` among the inequalities gives the rows `hi * b - a ≥ 0` and
  `a - lo * b ≥ 0`.
- `a = b` among the inequalities gives the rows `b - a ≥ 0` and `a - b ≥ 0`, which hold
  `a = b` without a row of `E`; [`warmup`](@ref PolytopeSamplers.warmup) finds the equality.
- `>` and `<` are `≥` and `≤`.

Throws a [`LIM.FormatError`](@ref) naming the line for input that LIM rejects or reads
differently than written: parentheses, division, exponents, `a * -b`, flows written
`to <- from`, ranges among the equalities, and the sections of models other than flow
networks (rates, markers, reactions, cost, profit).
"""
function read(path::AbstractString)
    return open(io -> read(io; source = String(path)), path)
end

function read(io::IO; source::AbstractString = "input")
    source = String(source)
    components, externals = String[], String[]
    flows, from, to = String[], String[], String[]
    params = Pair{String, Float64}[]
    vars = Pair{String, Linear}[]
    # Each lowercase name's kind, and its value in the table of that kind
    kinds = Dict{String, Symbol}()
    param_values = Dict{String, Float64}()
    flow_index = Dict{String, Int}()
    var_values = Dict{String, Linear}()
    eqs = Tuple{Int, String}[]                    # (line, text) of each statement
    ineqs = Tuple{Int, String}[]
    seen = Set{Symbol}()
    section, opened = :none, 0
    err(line, msg) = throw(FormatError(source, line, msg))
    function define!(line, name, kind)
        key = lowercase(name)
        haskey(kinds, key) && err(line, "$name is defined twice")
        kinds[key] = kind
        return key
    end
    function lookup(name)::Linear
        key = lowercase(name)
        kind = get(kinds, key, :none)
        kind == :none && throw(ArgumentError("unknown name $name"))
        kind == :parameter && return Linear(param_values[key])
        kind == :flow && return Linear(Dict(flow_index[key] => 1.0), 0.0)
        kind == :variable && return var_values[key]
        throw(ArgumentError("$name is a $kind and cannot appear in an expression"))
    end

    ln = 0
    for raw in eachline(io)
        ln += 1
        line = strip(first(split(raw, '!'; limit = 2)))
        isempty(line) && continue
        if startswith(line, '#')
            header = uppercase(replace(lstrip(==('#'), line), r"\s" => ""))
            isempty(header) && continue
            closing = startswith(header, "END")
            key = first(closing ? chop(header; head = 3, tail = 0) : header, 4)
            key in UNSUPPORTED && err(ln, "the $header section is for LIM models other than flow networks")
            haskey(SECTIONS, key) || err(ln, "unknown section $header")
            if closing
                SECTIONS[key] == section || err(ln, "$header does not close the open section")
                section = :none
            else
                section == :none || err(ln, "$header opens before the section opened on line $opened ends")
                SECTIONS[key] in seen && err(ln, "the $header section appears twice")
                section, opened = SECTIONS[key], ln
                push!(seen, section)
            end
            continue
        end
        section == :none && err(ln, "statement outside a section: $line")
        try
            if section in (:components, :externals)
                # `name` or `name = value`; the value of a stock is not used here
                name = String(strip(first(split(line, '='))))
                occursin(Regex("^$(NAME.pattern)\$"), name) || err(ln, "bad name $name")
                define!(ln, name, section == :components ? :component : :external)
                push!(section == :components ? components : externals, name)
            elseif section == :flows
                occursin("<-", line) && err(ln, "LIM reads flows as `from -> to` only")
                m = match(r"^(?:([^:]+):)?\s*(\S+)\s*->\s*(\S+)$", line)
                m === nothing && err(ln, "expected `name: from -> to`, found $line")
                # The name is the only optional capture; an unmatched one is ""
                cap = [c === nothing ? "" : String(c) for c in m.captures]
                a, b = cap[2], cap[3]
                name = isempty(cap[1]) ? "$a->$b" : String(strip(cap[1]))
                for c in (a, b)
                    get(kinds, lowercase(c), :none) in (:component, :external) ||
                        err(ln, "flow $name joins $c, which is not a component or external")
                end
                push!(flows, name)
                push!(from, a)
                push!(to, b)
                flow_index[define!(ln, name, :flow)] = length(flows)
            elseif section in (:parameters, :variables)
                lhs, rel, rhs = split_relation(tokenize(line))
                (rel == "=" && length(lhs) == 1 && lhs[1][1] == :id) || err(ln, "expected `name = expression`")
                v, ranged = evaluate(rhs, lookup)
                ranged && err(ln, "ranges are only read among the inequalities")
                if section == :parameters
                    isconstant(v) || err(ln, "parameter $(lhs[1][2]) depends on flows")
                    param_values[define!(ln, lhs[1][2], :parameter)] = v.constant
                    push!(params, lhs[1][2] => v.constant)
                else
                    var_values[define!(ln, lhs[1][2], :variable)] = v
                    push!(vars, lhs[1][2] => v)
                end
            else
                push!(section == :equalities ? eqs : ineqs, (ln, String(line)))
            end
        catch e
            e isa ArgumentError ? err(ln, e.msg) : rethrow()
        end
    end
    section == :none || err(ln, "the section opened on line $opened has no END")

    n = length(flows)
    index = Dict(lowercase(c) => i for (i, c) in enumerate(components))
    # Mass balances: inflows minus outflows of each component
    E = zeros(length(components), n)
    for j in 1:n
        i = get(index, lowercase(to[j]), 0)
        i > 0 && (E[i, j] += 1)
        i = get(index, lowercase(from[j]), 0)
        i > 0 && (E[i, j] -= 1)
    end
    Erows = [E[i, :] for i in axes(E, 1)]
    F = zeros(length(components))
    eqsrc = ["mass balance of $c" for c in components]
    eqlines = zeros(Int, length(components))
    Grows, H, ineqsrc, ineqlines = Vector{Float64}[], Float64[], String[], Int[]
    # `g ≥ 0` as the row `coef(g) x ≥ -const(g)`
    function addineq!(g, ln, src)
        push!(Grows, coefficients(g, n))
        push!(H, -g.constant)
        push!(ineqsrc, src)
        push!(ineqlines, ln)
        return
    end

    for (kind, statements) in ((:equalities, eqs), (:inequalities, ineqs))
        for (ln, text) in statements
            try
                lhs_t, rel, rhs_t = split_relation(tokenize(text))
                lhs, lranged = evaluate(lhs_t, lookup)
                lranged && err(ln, "LIM reads ranges on the right-hand side only")
                rhs, ranged = evaluate(rhs_t, lookup; pick = :lo)
                src = "line $ln: $text"
                if kind == :equalities
                    ranged && err(ln, "LIM reads ranges among the inequalities only")
                    rel == "=" || err(ln, "an inequality among the equalities")
                    g = rhs - lhs
                    push!(Erows, coefficients(g, n))
                    push!(F, -g.constant)
                    push!(eqsrc, src)
                    push!(eqlines, ln)
                elseif rel == "="
                    # `a = [lo, hi] * b`, or `a = b` with `lo = hi`
                    hi = ranged ? first(evaluate(rhs_t, lookup; pick = :hi)) : rhs
                    addineq!(hi - lhs, ln, src)
                    addineq!(lhs - rhs, ln, src)
                else
                    ranged && err(ln, "a range needs `=`")
                    addineq!(rel in (">", ">=") ? lhs - rhs : rhs - lhs, ln, src)
                end
            catch e
                e isa ArgumentError ? err(ln, e.msg) : rethrow()
            end
        end
    end

    stackrows(rows) = isempty(rows) ? zeros(0, n) : permutedims(reduce(hcat, rows))
    variables = [k => (coefficients(v, n), v.constant) for (k, v) in vars]
    return Model(
        source, components, externals, flows, from, to, params, variables,
        stackrows(Erows), F, eqsrc, eqlines, stackrows(Grows), H, ineqsrc, ineqlines, zeros(n),
    )
end

"""
    Polytope(m::LIM.Model; inequalities = :)

The polytope of the flows of `m`: `x .>= 0`, `E * x .== F` and `G * x .>= H`, which
`limSolve::xsample` samples uniformly. `inequalities` selects rows of `G` and `H`, all of
them by default, to compare the model with and without some of its constraints:

```julia
ecological = findall(>=(first_ecological_line), m.inequality_lines)
base = Polytope(m; inequalities = setdiff(eachindex(m.H), ecological))
```
"""
function PolytopeSamplers.Polytope(m::Model; inequalities = :)
    G, H = m.G[inequalities, :], m.H[inequalities]
    return Polytope(m.lower, fill(Inf, nflows(m)); A = -G, b = -H, C = m.E, d = m.F)
end

"""
    LIM.variable(m::LIM.Model, name, X)

The value of the variable `name` of `m` (case-insensitive) at the flow vector `X`, or at
each column of the matrix `X`.
"""
function variable(m::Model, name::AbstractString, X::AbstractVecOrMat{<:Real})
    i = findfirst(p -> lowercase(p.first) == lowercase(name), m.variables)
    i === nothing && throw(ArgumentError("$(basename(m.source)) has no variable $name"))
    coef, c = m.variables[i].second
    size(X, 1) == nflows(m) || throw(DimensionMismatch("X has $(size(X, 1)) rows, the model has $(nflows(m)) flows"))
    return X isa AbstractVector ? dot(coef, X) + c : vec(coef' * X) .+ c
end


"""
    LIM.variable_ranges(m::LIM.Model; inequalities = :, optimizer = HiGHS.Optimizer)

The smallest and largest value of each variable of `m` over the polytope of its flows, as
`limSolve::varranges` gives them, from two linear programs per variable: a named tuple of
the variable `names` and the vectors `lower` and `upper`. `inequalities` selects rows of
`G` as in [`Polytope(::LIM.Model)`](@ref). Uses [`ranges`](@ref PolytopeSamplers.ranges)
with the coefficients of the variables.
"""
function variable_ranges(m::Model; inequalities = :, kwargs...)
    names = first.(m.variables)
    isempty(names) && return (; names, lower = Float64[], upper = Float64[])
    A, c = variable_matrix(m, names)
    lower, upper = PolytopeSamplers.ranges(PolytopeSamplers.Polytope(m; inequalities), A; kwargs...)
    return (; names, lower = lower .+ c, upper = upper .+ c)
end

"""
    LIM.variable_matrix(m::LIM.Model, names = first.(m.variables)) -> (A, c)

The variables `names` of `m` (case-insensitive) as linear functions of the flows: the
matrix `A`, one row per name, and the vector `c` with `A * x .+ c` their values at the flow
vector `x`. A sum of variables is the sum of their rows, so its range is that of the summed
row in [`ranges`](@ref PolytopeSamplers.ranges), and two such sums give a plane for
[`projection`](@ref PolytopeSamplers.projection):

```julia
A, c = LIM.variable_matrix(m, ["AciProd", "YciProd", "WalProd"])
prey, predator = A[1, :] .+ A[2, :], A[3, :]
outline = projection(Polytope(m), [prey predator]') .+ [c[1] + c[2], c[3]]
```
"""
function variable_matrix(m::Model, names = first.(m.variables))
    index = Dict(lowercase(first(v)) => i for (i, v) in enumerate(m.variables))
    rows = map(names) do name
        i = get(index, lowercase(name), 0)
        i == 0 && throw(ArgumentError("$(basename(m.source)) has no variable $name"))
        i
    end
    A = zeros(length(rows), nflows(m))
    for (k, i) in enumerate(rows)
        A[k, :] = m.variables[i].second[1]
    end
    return A, [m.variables[i].second[2] for i in rows]
end

end
