# Archives of finished runs (#210): the methods of `write_archive` and `read_archive` are in
# `ext/PolytopeSamplersParquet2Ext.jl`; the metadata, the hash of a polytope and the
# splitting of a table into chains, shared with `read_draws`, are here.

"""
    PolytopeSamplers.constraint_hash(P::Polytope)

The SHA-256 of the constraints of `P` (its bounds, `A`, `b`, `C` and `d`, with their sizes),
as a hexadecimal string. Two polytopes have the same hash when their constraints are equal
as given, row order included, with `-0.0` counted as `0.0`. [`write_archive`](@ref)
records it, and [`read_archive`](@ref) checks it.
"""
function constraint_hash(P::Polytope)
    ctx = SHA2_256_CTX()
    for a in (P.lower, P.upper, P.A, P.b, P.C, P.d)
        update!(ctx, reinterpret(UInt8, Int64[size(a)...]))
        # column by column, so that a sparse matrix hashes as its dense copy
        for j in axes(a, 2)
            update!(ctx, reinterpret(UInt8, collect(view(a, :, j)) .+ 0.0)) # -0.0 + 0.0 is 0.0
        end
    end
    return bytes2hex(digest!(ctx))
end

constraint_hash(model::SamplingModel) = constraint_hash(geometry(model).polytope)

# The metadata of an archive of `chains`, from `model` (a Polytope, Warmup, Target or
# `nothing`) and the caller's `metadata`, whose keys the computed ones override
function archive_metadata(chains, model, metadata)
    meta = Dict{String, String}(string(k) => string(v) for (k, v) in metadata)
    meta["PolytopeSamplers"] = string(pkgversion(@__MODULE__))
    meta["julia"] = string(VERSION)
    meta["nchains"] = string(length(chains))
    meta["nvalues"] = string(size(first(chains), 1))
    meta["npoints"] = join((size(X, 2) for X in chains), ",")
    if allequal(size(X, 2) for X in chains) && size(first(chains), 2) >= 10
        d = diagnostics(chains)
        meta["min_ess"] = string(d.min_ess)
        meta["max_rhat"] = string(d.max_rhat)
    end
    if model !== nothing
        P = model isa Polytope ? model : geometry(model).polytope
        meta["polytope_sha256"] = constraint_hash(P)
        meta["polytope_nvars"] = string(nvars(P))
        meta["polytope_ninequalities"] = string(length(P.b))
        meta["polytope_nequalities"] = string(length(P.d))
        if !(model isa Polytope)
            w = geometry(model)
            meta["warmup_dimension"] = string(dimension(w))
            meta["warmup_radius"] = string(w.radius)
            # a SparseWarmup is rounded by its Dikin ellipsoid and needs bounded variables
            meta["warmup_rounded"] = string(w isa SparseWarmup || w.rounded)
            meta["warmup_bounded"] = string(w isa SparseWarmup || w.bounded)
        end
    end
    return meta
end

# Check the hash an archive records against `model`'s polytope
function check_archive_hash(meta, model)
    model === nothing && return
    recorded = get(meta, "polytope_sha256", nothing)
    recorded === nothing && throw(ArgumentError("the archive records no polytope hash to check"))
    P = model isa Polytope ? model : geometry(model).polytope
    recorded == constraint_hash(P) ||
        throw(ArgumentError("the archive's polytope hash $recorded differs from the polytope's, $(constraint_hash(P))"))
    return
end

# The chains of the columns of a wide table (`drawtable`): `values` holds one column per
# variable and `stats` the statistics columns, as a named tuple. Points are sorted by
# iteration within each chain; chains `1:nchains` without rows are empty.
function split_chains(chain, iteration, values, stats::NamedTuple, nchains)
    chains = Matrix{Float64}[]
    iterations = Vector{Int}[]
    chain_stats = isempty(stats) ? nothing : NamedTuple[]
    for j in 1:nchains
        rows = findall(==(j), chain)
        rows = rows[sortperm(iteration[rows])]
        X = Matrix{Float64}(undef, length(values), length(rows))
        for (i, v) in enumerate(values)
            X[i, :] = v[rows]
        end
        push!(chains, X)
        push!(iterations, Vector{Int}(iteration[rows]))
        chain_stats === nothing || push!(chain_stats, map(v -> collect(v[rows]), stats))
    end
    return chains, iterations, chain_stats
end

"""
    write_archive(path, chains; names = nothing, iterations = nothing, stats = nothing,
                  model = nothing, metadata = Dict(), compression = :zstd)

Write `chains`, a matrix with a point per column or a vector of them, to the Parquet file
`path`, one row group per chain, in the wide form of [`drawtable`](@ref) (which takes
`names`, `iterations` and `stats`). Parquet compresses by column (`compression` is
`:zstd`, `:snappy`, `:gzip`, `:brotli` or `:uncompressed`) and is read by every data tool,
so it suits keeping finished runs. Needs Parquet2.jl: `using Parquet2` loads this method.

The file's key-value metadata holds the caller's `metadata` (such as the method, seeds and
thinning) and, overriding it, the package and Julia versions, the number of chains,
variables and points, the smallest ESS and largest R̂ of the chains when they have equal
lengths of at least 10 points, and, given the `model` (a [`Polytope`](@ref),
[`Warmup`](@ref) or [`Target`](@ref)), the polytope's sizes and
[`PolytopeSamplers.constraint_hash`](@ref), and the warmup's dimension, radius and
rounding. [`read_archive`](@ref) checks the hash against a polytope.

To archive the Arrow stream of a long run ([`write_draws`](@ref)) when it ends:

```julia
r = read_draws("run.arrow")
write_archive("run.parquet", r.chains; r.names, r.iterations, r.stats, model = w, r.metadata)
```
"""
function write_archive end

"""
    read_archive(path; model = nothing)

Read a file written by [`write_archive`](@ref). Returns a named tuple like
[`read_draws`](@ref): `chains` (one matrix per chain, the shape [`diagnostics`](@ref)
takes), `iterations`, `names`, `stats` (`nothing` without them) and `metadata`. Given a
`model` (a [`Polytope`](@ref), [`Warmup`](@ref) or [`Target`](@ref)), throws an
`ArgumentError` unless the archive's recorded constraint hash matches its polytope. Needs
Parquet2.jl.
"""
function read_archive end
