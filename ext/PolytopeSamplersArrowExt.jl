module PolytopeSamplersArrowExt

using AbstractMCMC: AbstractMCMC, AbstractMCMCEnsemble
using Arrow: Arrow
using LinearAlgebra: mul!
using PolytopeSamplers: PolytopeSamplers, PolytopeSampler, SamplingModel, chain_state, foreach_state,
    geometry
using Random: AbstractRNG, default_rng

# The Arrow stream of a run, shared by its chains. `closed` stops chains still running
# after the run has thrown from writing to the closed file.
mutable struct Output
    const writer::Arrow.Writer
    const lock::ReentrantLock
    closed::Bool
end

# The points of one chain, collected into blocks of `size(values, 2)` and appended to the
# stream when a block is full
mutable struct BlockWriter{A, S}
    const output::Output
    const chain::Int
    const names::Vector{Symbol} # of the value columns, then the statistics
    const transform::A # `nothing`, or the matrix whose rows are written
    const values::Matrix{Float64}
    const stats::S # `nothing`, or a vector of the statistics of the block's steps
    const first::Int # iteration of the first kept point
    const thinning::Int
    len::Int # points in the block
    count::Int # points kept so far
end

function (b::BlockWriter)(c)
    b.len += 1
    b.count += 1
    v = view(b.values, :, b.len)
    b.transform === nothing ? copyto!(v, c.x) : mul!(v, b.transform, c.x)
    b.stats === nothing || (b.stats[b.len] = AbstractMCMC.getstats(c))
    b.len == size(b.values, 2) && flush_block!(b)
    return
end

function flush_block!(b::BlockWriter)
    b.len == 0 && return
    r = 1:b.len
    columns = Any[fill(b.chain, b.len), [b.first + (i - 1) * b.thinning for i in (b.count - b.len + 1):b.count]]
    append!(columns, [b.values[i, r] for i in axes(b.values, 1)])
    b.stats === nothing || append!(columns, [getfield.(b.stats[r], k) for k in keys(b.stats[1])])
    table = NamedTuple{(:chain, :iteration, b.names...)}(Tuple(columns))
    b.len = 0
    lock(b.output.lock) do
        b.output.closed && error("the file of write_draws is closed; the run has stopped")
        Arrow.write(b.output.writer, table)
    end
    return
end

function check_write_args(block, names, nvalues)
    block >= 1 || throw(ArgumentError("block must be at least 1, got $block"))
    names === nothing || length(names) == nvalues ||
        throw(DimensionMismatch("names has $(length(names)) names for $nvalues columns"))
    return
end

function PolytopeSamplers.write_draws(
        path::AbstractString, rng::AbstractRNG, model::SamplingModel, method::PolytopeSampler,
        n::Integer; kwargs...,
    )
    return only(write_chains(path, rng, model, method, nothing, n, 1; kwargs...))
end

function PolytopeSamplers.write_draws(
        path::AbstractString, rng::AbstractRNG, model::SamplingModel, method::PolytopeSampler,
        ensemble::AbstractMCMCEnsemble, n::Integer, nchains::Integer; kwargs...,
    )
    return write_chains(path, rng, model, method, ensemble, n, nchains; kwargs...)
end

function PolytopeSamplers.write_draws(path::AbstractString, model::SamplingModel, args...; kwargs...)
    return PolytopeSamplers.write_draws(path, default_rng(), model, args...; kwargs...)
end

# Run the chains of `write_draws` (a single chain when `ensemble` is `nothing`)
function write_chains(
        path, rng, model, method, ensemble, n, nchains;
        block::Integer = 1000, names = nothing, transform = nothing, stats::Bool = false,
        discard_initial::Integer = 0, thinning::Integer = 1, kwargs...,
    )
    nvars = length(geometry(model).center)
    transform === nothing || size(transform, 2) == nvars ||
        throw(DimensionMismatch("transform has $(size(transform, 2)) columns, the polytope has $nvars variables"))
    A = transform === nothing ? nothing : Matrix{Float64}(transform)
    nvalues = A === nothing ? nvars : size(A, 1)
    check_write_args(block, names, nvalues)
    letter = A === nothing ? "x" : "y"
    value_names = Symbol.(something(names, ["$letter[$i]" for i in 1:nvalues]))
    # the type of the statistics, from a state that has not stepped
    statistics = stats ? AbstractMCMC.getstats(chain_state(method, model)) : (;)
    metadata = Dict(
        "PolytopeSamplers" => string(pkgversion(PolytopeSamplers)), "method" => repr(method),
        "n" => string(n), "nchains" => string(nchains), "discard_initial" => string(discard_initial),
        "thinning" => string(thinning), "nvalues" => string(nvalues),
    )
    io = open(path, "w")
    output = Output(open(Arrow.Writer, io; file = false, metadata), ReentrantLock(), false)
    writers = [
        BlockWriter(
            output, j, [value_names; collect(keys(statistics))], A, Matrix{Float64}(undef, nvalues, block),
            stats ? Vector{typeof(statistics)}(undef, block) : nothing, discard_initial + 1, thinning, 0, 0,
        ) for j in 1:nchains
    ]
    try
        args = (; discard_initial, thinning, kwargs...)
        return if ensemble === nothing
            [foreach_state(only(writers), rng, model, method, n; args...)]
        else
            foreach_state(writers, rng, model, method, ensemble, n; args...)
        end
    finally
        # the partial blocks, also of a run that threw, then the end of the stream
        lock(output.lock) do
            for b in writers
                b.len > 0 && flush_block!(b)
            end
            output.closed = true
        end
        close(output.writer)
        close(io)
    end
end

function PolytopeSamplers.read_draws(path::AbstractString)
    metadata = Dict{String, String}()
    nvalues = 0
    names = String[]
    columns = Dict{Int, Vector{Any}}() # per chain: iterations, values, statistics
    stat_names = Symbol[]
    for t in Arrow.Stream(path)
        if isempty(metadata)
            merge!(metadata, Dict(Arrow.getmetadata(t)))
            nvalues = parse(Int, metadata["nvalues"])
            colnames = propertynames(t)
            names = String.(collect(colnames[3:(2 + nvalues)]))
            stat_names = collect(colnames[(3 + nvalues):end])
        end
        chain = first(t.chain)
        cols = get!(columns, chain) do
            Any[Int[], Matrix{Float64}[], [Any[] for _ in stat_names]]
        end
        append!(cols[1], t.iteration)
        X = Matrix{Float64}(undef, nvalues, length(t.chain))
        for (i, nm) in enumerate(names)
            X[i, :] = getproperty(t, Symbol(nm))
        end
        push!(cols[2], X)
        for (k, s) in enumerate(stat_names)
            append!(cols[3][k], getproperty(t, s))
        end
    end
    # a chain with no complete block has an empty matrix
    nchains = max(parse(Int, get(metadata, "nchains", "0")), maximum(keys(columns); init = 0))
    chains = Matrix{Float64}[]
    iterations = Vector{Int}[]
    stats = isempty(stat_names) ? nothing : NamedTuple[]
    for j in 1:nchains
        cols = get(columns, j, nothing)
        if cols === nothing
            push!(chains, zeros(nvalues, 0))
            push!(iterations, Int[])
            stats === nothing || push!(stats, NamedTuple{Tuple(stat_names)}(Tuple(Any[] for _ in stat_names)))
            continue
        end
        order = sortperm(cols[1])
        X = reduce(hcat, cols[2])
        push!(chains, X[:, order])
        push!(iterations, cols[1][order])
        stats === nothing ||
            push!(stats, NamedTuple{Tuple(stat_names)}(Tuple(map(identity, v[order]) for v in cols[3])))
    end
    return (; chains, iterations, names, stats, metadata)
end

end
