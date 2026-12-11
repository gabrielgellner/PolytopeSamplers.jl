# Checkpoints of chains and saved warmups (#211), in files of Julia's Serialization
# standard library. The files hold Base types and the package's sampler structs only, so
# they read back under the same Julia and package versions; the warmup's cache, with its
# lock and optimizer, and a target's log density are rebuilt on load.

# The fields of a chain state that a checkpoint saves: the arrays and numbers that a step
# changes. The warmup, the method, the density and the read-only matrices shared by chains
# come from the model on load.
function state_fields(c)
    T = typeof(c)
    saved = Dict{Symbol, Any}()
    for f in fieldnames(T)
        f in (:Gt, :GG, :zpoints) && continue
        v = getfield(c, f)
        if v isa Array{<:Number}
            saved[f] = copy(v)
        elseif v isa Number && !isconst(T, f)
            saved[f] = v
        end
    end
    return saved
end

# A new chain state of `method` on `model` with the saved fields
function restore_state(method, model, saved)
    c = chain_state(method, model)
    T = typeof(c)
    for (f, v) in saved
        hasfield(T, f) || throw(ArgumentError("the checkpoint is of another kind of chain state"))
        if isconst(T, f)
            dest = getfield(c, f)
            dest isa Array || throw(ArgumentError("the checkpoint is of another kind of chain state"))
            size(dest) == size(v) || throw(DimensionMismatch("the checkpoint's $f has size $(size(v)), the model's $(size(dest))"))
            copyto!(dest, v)
        else
            setfield!(c, f, v)
        end
    end
    return c
end

const CHECKPOINT_FORMAT = 1

"""
    save_checkpoint(path, state, rng; draws = 0)

Save a chain's `state` (returned by [`foreach_draw`](@ref), [`write_draws`](@ref) or
`AbstractMCMC.step`), its random number generator `rng` and the number of points it has
kept, `draws`, to the file `path`. The file is written to a temporary file and then renamed,
so a crash during the write leaves the previous checkpoint. [`load_checkpoint`](@ref)
reads it, and passing the state as `initial_state` and the generator as `rng` continues the
chain with the same random stream.

The file is in the format of Julia's Serialization standard library, read by the same
versions of Julia and PolytopeSamplers. It holds the state's arrays and counters, the
method, and the SHA-256 of the polytope's constraints; the model itself is passed again on
load.
"""
function save_checkpoint(path::AbstractString, c, rng::AbstractRNG; draws::Integer = 0)
    w = c.warmup::Union{Warmup, SparseWarmup}
    data = (;
        format = CHECKPOINT_FORMAT, package = string(pkgversion(@__MODULE__)), julia = string(VERSION),
        method = c.method, state_type = string(nameof(typeof(c))), fields = state_fields(c),
        rng = copy(rng), draws = Int(draws), polytope_sha256 = constraint_hash(w.polytope),
    )
    atomic_write(io -> serialize(io, data), path)
    return path
end

"""
    load_checkpoint(path, model)

Read a checkpoint of [`save_checkpoint`](@ref) for `model`, the [`Warmup`](@ref) or
[`Target`](@ref) the chain sampled. Returns a named tuple: `state`, `rng`, `draws` and
`method`. Throws an `ArgumentError` when the polytope of `model` is not the one the
checkpoint was saved from, judged by the SHA-256 of its constraints.
"""
function load_checkpoint(path::AbstractString, model::SamplingModel)
    data = open(deserialize, path)
    data isa NamedTuple && get(data, :format, 0) == CHECKPOINT_FORMAT && haskey(data, :fields) ||
        throw(ArgumentError("$path is not a checkpoint of PolytopeSamplers"))
    hash = constraint_hash(model)
    data.polytope_sha256 == hash ||
        throw(ArgumentError("the checkpoint was saved from another polytope (constraint hash $(data.polytope_sha256), the model's $hash)"))
    state = restore_state(data.method, model, data.fields)
    return (; state, data.rng, data.draws, data.method)
end

# Write a file through a temporary file in the same directory and a rename, which replaces
# the old file in one step
function atomic_write(write_to, path)
    dir = dirname(abspath(path))
    tmp, io = mktemp(dir; cleanup = false)
    try
        write_to(io)
        close(io)
        mv(tmp, path; force = true)
    catch
        close(io)
        rm(tmp; force = true)
        rethrow()
    end
    return path
end

"""
    save_warmup(path, w::Warmup)

Save a warmup to the file `path`, so that a large polytope's linear programs and rounding
run once for many runs: the polytope, the transform, the center, the constraints in `z`,
and the extreme points and billiard-walk matrices computed so far. [`load_warmup`](@ref)
reads it. The file is in the format of Julia's Serialization standard library, read by the
same versions of Julia and PolytopeSamplers, and holds Base types only.
"""
function save_warmup(path::AbstractString, w::Warmup)
    P, cache = w.polytope, w.cache
    data = lock(cache.lock) do
        (;
            format = CHECKPOINT_FORMAT, package = string(pkgversion(@__MODULE__)), julia = string(VERSION),
            polytope = (; P.lower, P.upper, P.A, P.b, P.C, P.d), polytope_sha256 = constraint_hash(P),
            w.points, w.center, w.transform, w.G, w.h, w.zpoints, w.radius, w.rounded, w.removed, w.bounded,
            cache = (; cache.reflections, cache.trajectory_length, cache.points, cache.zpoints),
        )
    end
    atomic_write(io -> serialize(io, data), path)
    return path
end

"""
    load_warmup(path; polytope = nothing, optimizer = HiGHS.Optimizer)

Read a warmup saved by [`save_warmup`](@ref), with `optimizer` for its later linear
programs (such as those of [`ranges`](@ref)). Throws an `ArgumentError` when the file's
polytope does not match the SHA-256 recorded with it, or, given `polytope`, when the two
polytopes' constraints differ.
"""
function load_warmup(path::AbstractString; polytope = nothing, optimizer = HiGHS.Optimizer)
    data = open(deserialize, path)
    data isa NamedTuple && get(data, :format, 0) == CHECKPOINT_FORMAT && haskey(data, :transform) ||
        throw(ArgumentError("$path is not a warmup saved by PolytopeSamplers"))
    p = data.polytope
    P = dense(Polytope(p.lower, p.upper, p.A, p.b, p.C, p.d))
    constraint_hash(P) == data.polytope_sha256 ||
        throw(ArgumentError("the polytope in $path does not match its recorded constraint hash"))
    polytope === nothing || constraint_hash(polytope) == data.polytope_sha256 ||
        throw(ArgumentError("the warmup in $path is of another polytope"))
    c = data.cache
    cache = WarmupCache(c.reflections, c.trajectory_length, c.points, c.zpoints, optimizer, ReentrantLock())
    return Warmup(
        P, data.points, data.center, data.transform, data.G, data.h, data.zpoints, data.radius,
        data.rounded, data.removed, data.bounded, cache,
    )
end
