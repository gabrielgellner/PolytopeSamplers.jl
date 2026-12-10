# Results as tables (#209). A named tuple of equal-length vectors is a Tables.jl table, so
# CSV.jl, Arrow.jl, DataFrames and DuckDB take these without a dependency on Tables.jl.

"""
    drawtable(chains; names = nothing, iterations = nothing, stats = nothing, long = false)

The points of `chains`, one matrix with a point per column or a vector of them as
returned by [`sample`](@ref) and [`read_draws`](@ref), as a table: a named tuple of
equal-length vectors, which every Tables.jl sink takes (`CSV.write`, `Arrow.write`,
`DataFrame`).

The wide form has the columns `chain`, `iteration` and one per variable, named by `names`
(default `x[1]`, `x[2]`, …; for a [`LIM`](@ref) model, its `flows`), one row per point.
`iterations`, one vector per chain, numbers the points (default `1, 2, …`), and `stats`,
one named tuple of vectors per chain such as `read_draws` returns, adds their columns.

With `long = true` the table has the columns `chain`, `iteration`, `variable` and `value`,
one row per point and variable, for plotting and grouped summaries; it leaves out `stats`.

# Examples
```julia
chains = sample(Xoshiro(1), P, BilliardWalk(), MCMCThreads(), 1000, 4)
CSV.write("draws.csv", drawtable(chains; names = ["a", "b"]))

r = read_draws("draws.arrow")
DataFrame(drawtable(r.chains; r.names, r.iterations, r.stats))
```
"""
function drawtable(
        chains::AbstractVector{<:AbstractMatrix{<:Real}}; names = nothing, iterations = nothing,
        stats = nothing, long::Bool = false,
    )
    isempty(chains) && throw(ArgumentError("no chains given"))
    allequal(size(X, 1) for X in chains) || throw(DimensionMismatch("chains must all have the same number of variables"))
    nv = size(first(chains), 1)
    names = String.(something(names, ["x[$i]" for i in 1:nv]))
    length(names) == nv || throw(DimensionMismatch("names has $(length(names)) names, the chains have $nv variables"))
    iterations = something(iterations, [1:size(X, 2) for X in chains])
    length(iterations) == length(chains) && all(length(it) == size(X, 2) for (it, X) in zip(iterations, chains)) ||
        throw(DimensionMismatch("iterations must hold one vector per chain, with one entry per point"))
    lengths = [size(X, 2) for X in chains]
    chain = reduce(vcat, [fill(j, n) for (j, n) in enumerate(lengths)])
    iteration = reduce(vcat, [collect(Int, it) for it in iterations])
    if long
        # rows ordered by chain, then point, then variable
        return (;
            chain = repeat(chain; inner = nv), iteration = repeat(iteration; inner = nv),
            variable = repeat(names, length(iteration)),
            value = reduce(vcat, [vec(Matrix{Float64}(X)) for X in chains]),
        )
    end
    columns = Any[chain, iteration]
    for i in 1:nv
        push!(columns, reduce(vcat, [Vector{Float64}(X[i, :]) for X in chains]))
    end
    stat_names = Symbol[]
    if stats !== nothing
        length(stats) == length(chains) || throw(DimensionMismatch("stats must hold one named tuple per chain"))
        stat_names = collect(keys(first(stats)))
        for k in stat_names
            push!(columns, reduce(vcat, [collect(s[k]) for s in stats]))
        end
    end
    keys_ = (:chain, :iteration, Symbol.(names)..., stat_names...)
    allunique(keys_) || throw(ArgumentError("column names must be unique, got $(collect(keys_))"))
    return NamedTuple{keys_}(Tuple(columns))
end

drawtable(X::AbstractMatrix{<:Real}; kwargs...) = drawtable([X]; kwargs...)

"""
    summarytable(d; names = nothing)

The per-variable results of [`diagnostics`](@ref) as a table with one row per variable:
`variable` (named by `names`, default `x[1]`, `x[2]`, …), `mean`, `std`, `mcse_mean`,
`mcse_std`, `ess` and `rhat`. Like [`drawtable`](@ref), it is a named tuple of vectors,
which every Tables.jl sink takes.

The ranges of the variables are a table already as `LIM.variable_ranges(m)`; for
[`ranges`](@ref), build one with `lower, upper = ranges(w); (; variable = names, lower,
upper)`.
"""
function summarytable(d::NamedTuple; names = nothing)
    nv = length(d.mean)
    variable = String.(something(names, ["x[$i]" for i in 1:nv]))
    length(variable) == nv || throw(DimensionMismatch("names has $(length(variable)) names, the diagnostics have $nv variables"))
    return (; variable, d.mean, d.std, d.mcse_mean, d.mcse_std, d.ess, d.rhat)
end
