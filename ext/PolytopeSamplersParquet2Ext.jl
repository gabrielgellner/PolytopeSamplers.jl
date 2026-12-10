module PolytopeSamplersParquet2Ext

using Parquet2: Parquet2
using PolytopeSamplers: PolytopeSamplers, archive_metadata, check_archive_hash, drawtable, split_chains

function PolytopeSamplers.write_archive(
        path::AbstractString, chains::AbstractVector{<:AbstractMatrix{<:Real}};
        names = nothing, iterations = nothing, stats = nothing, model = nothing,
        metadata = Dict{String, String}(), compression::Symbol = :zstd,
    )
    # the whole table first, for its checks
    drawtable(chains; names, iterations, stats)
    meta = archive_metadata(chains, model, metadata)
    # one row group per chain
    parts = map(eachindex(chains)) do j
        t = drawtable(
            [chains[j]]; names, iterations = iterations === nothing ? nothing : [iterations[j]],
            stats = stats === nothing ? nothing : [stats[j]],
        )
        merge(t, (; chain = fill(j, length(t.chain))))
    end
    open(path, "w") do io
        fw = Parquet2.FileWriter(io, path; metadata = meta, compression_codec = compression)
        Parquet2.writeiterable!(fw, parts)
    end
    return path
end

function PolytopeSamplers.write_archive(path::AbstractString, X::AbstractMatrix{<:Real}; kwargs...)
    return PolytopeSamplers.write_archive(path, [X]; kwargs...)
end

function PolytopeSamplers.read_archive(path::AbstractString; model = nothing)
    ds = Parquet2.Dataset(path)
    meta = Dict{String, String}(string(k) => string(v) for (k, v) in Parquet2.metadata(ds))
    check_archive_hash(meta, model)
    nvalues = parse(Int, meta["nvalues"])
    colnames = names(ds)
    names_ = colnames[3:(2 + nvalues)]
    stat_names = Tuple(Symbol.(colnames[(3 + nvalues):end]))
    load(name) = collect(Parquet2.load(ds, name))
    values = [load(nm) for nm in names_]
    stats = NamedTuple{stat_names}(Tuple(load(String(s)) for s in stat_names))
    chains, iterations, chain_stats = split_chains(
        load("chain"), load("iteration"), values, stats, parse(Int, meta["nchains"]),
    )
    return (; chains, iterations, names = names_, stats = chain_stats, metadata = meta)
end

end
