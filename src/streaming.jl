# Streaming draws to a function (#207). `sample` copies every kept point into a transition
# and stores it, and `AbstractMCMC.steps` allocates a transition per draw, so a long run
# that only reduces its draws (a histogram, a running mean) holds them all or allocates
# for each. `foreach_draw` runs the same allocation-free steps as `sample` and hands each
# kept point to a function without copying it.

"""
    foreach_draw(f, [rng], model, method, n; discard_initial = 0, thinning = 1,
                 initial_params = nothing, initial_state = nothing, checkpoint = nothing,
                 checkpoint_every = 10_000, resume = nothing, progress = false)
    foreach_draw(fs::AbstractVector, [rng], model, method, ensemble, n; kwargs...)

Run a chain of `method` on `model`, a [`Warmup`](@ref) or a [`Target`](@ref), and call
`f(x)` on each of its `n` kept points, without storing them. The chain discards
`discard_initial` steps and keeps every `thinning`-th point, as [`sample`](@ref) does, and
with the same `rng` it visits the same points as `sample(rng, model, method, n; ...)`.

`x` is the chain's own buffer, overwritten by the next step: reduce it inside `f`, and
`copy(x)` to keep it. The steps allocate nothing, so with an `f` that allocates nothing a
run of any length allocates only at its start.

With an `ensemble`, `MCMCThreads()` or `MCMCSerial()`, run one chain per element of `fs`
and call `fs[j](x)` on the points of chain `j`. With `MCMCThreads()` the chains run on
separate tasks, so each function only sees its own chain and needs no lock; merge their
results after the run. Each chain has its own random number generator, seeded from `rng`
as `sample(rng, model, method, ensemble, n, length(fs))` seeds its chains, and visits the
same points as that chain. `initial_params` and `initial_state` then hold one entry per
chain.

Returns the final state of the chain (a vector of states with an ensemble). Passing it as
`initial_state` to `foreach_draw` or `sample` continues the chain from where it stopped;
the first kept point of the continued chain comes `discard_initial + 1` steps after the
state, so `discard_initial = thinning - 1` keeps the spacing of the earlier draws. As with
`sample`, the chain continues from a copy of `initial_state`.

With `progress = true`, or a number of seconds between reports (`true` is 10), the run logs
its progress through the logging system (`@info`), which a run in the background sends to
its log: the points kept by each chain, their steps per second, and the time left, set by
the slowest chain when the chains run in parallel. On machines with performance and
efficiency cores the chains run at different speeds; see the guide to parallel sampling.

With `checkpoint`, a directory, each chain `j` saves its state, its random number
generator and the number of points kept to `chain\$j.jls` there ([`save_checkpoint`](@ref))
every `checkpoint_every` kept points and at the end. `resume`, such a directory, continues
each chain from its checkpoint with the same `n`, `discard_initial` and `thinning`, so that
the points kept before the checkpoint followed by those of the resumed run are the points
of the uninterrupted run. Points kept after the last checkpoint and before the
interruption come again. With an ensemble, pass the same `rng` as the interrupted run: a
chain that stopped before its first checkpoint starts again from its seed.

# Examples
```julia
w = warmup(Xoshiro(1), P)

# the running mean of the first variable
total = Ref(0.0)
foreach_draw(x -> total[] += x[1], Xoshiro(2), w, BilliardWalk(), 10^6)
total[] / 10^6

# one accumulator per chain, run on separate threads, merged after
sums = [zeros(length(w.center)) for _ in 1:4]
foreach_draw([x -> s .+= x for s in sums], Xoshiro(2), w, BilliardWalk(), MCMCThreads(), 10^6)
sum(sums) / (4 * 10^6)  # the mean of every variable
```
"""
function foreach_draw(
        f, rng::AbstractRNG, model::SamplingModel, method::PolytopeSampler, n::Integer; kwargs...,
    )
    return foreach_state(OnPoint(f), rng, model, method, n; kwargs...)
end

function foreach_draw(f, model::SamplingModel, method::PolytopeSampler, n::Integer; kwargs...)
    return foreach_draw(f, default_rng(), model, method, n; kwargs...)
end

function foreach_draw(
        fs::AbstractVector, rng::AbstractRNG, model::SamplingModel, method::PolytopeSampler,
        ensemble::AbstractMCMCEnsemble, n::Integer; kwargs...,
    )
    return foreach_state(map(OnPoint, fs), rng, model, method, ensemble, n; kwargs...)
end

function foreach_draw(
        fs::AbstractVector, model::SamplingModel, method::PolytopeSampler,
        ensemble::AbstractMCMCEnsemble, n::Integer; kwargs...,
    )
    return foreach_draw(fs, default_rng(), model, method, ensemble, n; kwargs...)
end

# `f` called on the point of a chain state
struct OnPoint{F}
    f::F
end
(o::OnPoint)(c) = o.f(c.x)

# `foreach_draw` with `g` called on the chain state after each kept step, for writers that
# also record the step statistics (`AbstractMCMC.getstats`)
function foreach_state(
        g, rng::AbstractRNG, model::SamplingModel, method::PolytopeSampler, n::Integer;
        discard_initial::Integer = 0, thinning::Integer = 1, initial_params = nothing,
        initial_state = nothing, checkpoint = nothing, checkpoint_every::Integer = 10_000,
        resume = nothing, progress = false, chain::Integer = 1, missing_ok::Bool = false,
        tracker = nothing, final_report::Bool = true,
    )
    check_draw_args(n, discard_initial, thinning)
    checkpoint_every >= 1 || throw(ArgumentError("checkpoint_every must be positive, got $checkpoint_every"))
    initial_state === nothing || initial_params === nothing ||
        throw(ArgumentError("pass initial_params or initial_state, not both"))
    resume === nothing || (initial_state === nothing && initial_params === nothing) ||
        throw(ArgumentError("a resumed chain continues from its checkpoint; pass no initial_params or initial_state"))
    start = 0
    # a chain of an ensemble that stopped before its first checkpoint starts again
    if resume !== nothing && !isfile(checkpoint_file(resume, chain))
        missing_ok || throw(ArgumentError("$resume holds no checkpoint of chain $chain"))
        resume = nothing
    end
    c = if resume !== nothing
        saved = load_checkpoint(checkpoint_file(resume, chain), model)
        saved.method == method ||
            throw(ArgumentError("the checkpoint is of $(saved.method), not $method"))
        rng, start = saved.rng, saved.draws
        saved.state
    elseif initial_state === nothing
        # `sample`'s first step from a new state, which `skip!` and `step!` below take
        start_state(method, model, something(initial_params, rng))
    else
        copy_state(initial_state)
    end
    save = if checkpoint === nothing
        nothing
    else
        mkpath(checkpoint)
        file = checkpoint_file(checkpoint, chain)
        (c, rng, draws) -> save_checkpoint(file, c, rng; draws)
    end
    every = progress_interval(progress)
    own = tracker === nothing && every !== nothing
    own && (tracker = Progress(1, n, thinning, false, every))
    c = run_draws!(g, rng, c, n, discard_initial, thinning; start, save, every = checkpoint_every, tracker, chain)
    own && final_report && log_progress(tracker, time(); final = true)
    return c
end

# The checkpoint file of chain `j` in the directory `dir`
checkpoint_file(dir, j) = joinpath(dir, "chain$j.jls")

# The points a chain kept by its checkpoint in `dir`, for writers that number them; 0 when
# the chain stopped before its first checkpoint
function checkpoint_draws(dir, j)
    file = checkpoint_file(dir, j)
    return isfile(file) ? open(deserialize, file).draws : 0
end

function foreach_state(
        gs::AbstractVector, rng::AbstractRNG, model::SamplingModel, method::PolytopeSampler,
        ensemble::AbstractMCMCEnsemble, n::Integer;
        discard_initial::Integer = 0, thinning::Integer = 1, initial_params = nothing,
        initial_state = nothing, progress = false, final_report::Bool = true, kwargs...,
    )
    ensemble isa Union{MCMCThreads, MCMCSerial} ||
        throw(ArgumentError("streamed chains run with MCMCThreads() or MCMCSerial(); the functions of MCMCDistributed() chains would run on other processes"))
    nchains = length(gs)
    nchains >= 1 || throw(ArgumentError("pass one function per chain"))
    for (name, v) in (("initial_params", initial_params), ("initial_state", initial_state))
        v === nothing || length(v) == nchains ||
            throw(ArgumentError("$name must hold one entry per chain, $nchains, got $(length(v))"))
    end
    check_draw_args(n, discard_initial, thinning)
    resume = get(kwargs, :resume, nothing)
    resume === nothing || any(j -> isfile(checkpoint_file(resume, j)), 1:nchains) ||
        throw(ArgumentError("$resume holds no checkpoints of these chains"))
    # AbstractMCMC's seeds for the chains of an ensemble, so that the chains are those of
    # `sample`
    seeds = rand(rng, UInt, nchains)
    every = progress_interval(progress)
    tracker = every === nothing ? nothing : Progress(nchains, n, thinning, ensemble isa MCMCSerial, every)
    chain(j) = foreach_state(
        gs[j], seed!(copy(rng), seeds[j]), model, method, n;
        discard_initial, thinning,
        initial_params = initial_params === nothing ? nothing : initial_params[j],
        initial_state = initial_state === nothing ? nothing : initial_state[j], chain = j,
        missing_ok = true, tracker, kwargs...,
    )
    states = run_chains(chain, nchains, ensemble)
    tracker === nothing || !final_report || log_progress(tracker, time(); final = true)
    return states
end

# The results of `chain(j)` for each chain, on separate tasks with `MCMCThreads()`
function run_chains(chain, nchains, ensemble)
    ensemble isa MCMCSerial && return map(chain, 1:nchains)
    tasks = [Threads.@spawn(chain(j)) for j in 1:nchains]
    # every chain stops before the error of one is thrown, so that no chain still calls its
    # function, such as a writer whose file the caller then closes
    for t in tasks
        try
            wait(t)
        catch e
            e isa TaskFailedException || rethrow()
        end
    end
    return map(fetch, tasks)
end

function check_draw_args(n, discard_initial, thinning)
    n >= 1 || throw(ArgumentError("n must be at least 1, got $n"))
    discard_initial >= 0 || throw(ArgumentError("discard_initial must be non-negative, got $discard_initial"))
    thinning >= 1 || throw(ArgumentError("thinning must be positive, got $thinning"))
    return
end

# Draws between the checks of `check_state`, whose warnings allocate and so stay out of the
# loop of `draws!`
const CHECK_EVERY = 10_000

# The `n` kept points of a chain from state `c`: `discard_initial` steps that skip `x`,
# then `n` points `thinning` steps apart. From a new state these are the moves of
# `AbstractMCMC.step` with `inner_discard_initial` and `inner_thinning`, and from a
# continued state those of AbstractMCMC's loop, which runs `discard_initial` steps before
# the first kept one. A chain resumed from a checkpoint has kept `start` points and keeps
# the others `thinning` steps apart. `save(c, rng, done)`, unless `nothing`, writes a
# checkpoint every `every` points and at the end.
function run_draws!(
        g::G, rng::AbstractRNG, c, n, discard_initial, thinning;
        start = 0, save = nothing, every = CHECK_EVERY, tracker = nothing, chain = 1,
    ) where {G}
    done = start
    if done == 0
        skip!(rng, c, discard_initial)
        step!(rng, c)
        check_state(c)
        g(c)
        done = 1
        save === nothing || done % every == 0 && save(c, rng, done)
    end
    tracker === nothing || report!(tracker, chain, done, start)
    while done < n
        block = min(CHECK_EVERY, n - done)
        save === nothing || (block = min(block, every - done % every))
        tracker === nothing || (block = min(block, PROGRESS_BLOCK))
        draws!(g, rng, c, block, thinning)
        check_state(c)
        done += block
        save === nothing || done % every == 0 && save(c, rng, done)
        tracker === nothing || report!(tracker, chain, done, start)
    end
    # the end of the run, unless it was the last checkpoint
    save === nothing || done % every == 0 || save(c, rng, done)
    return c
end

# `n` states, each `thinning` steps after the last, handed to `g`; allocation free when `g` is
function draws!(g::G, rng::AbstractRNG, c, n, thinning) where {G}
    for _ in 1:n
        skip!(rng, c, thinning - 1)
        step!(rng, c)
        g(c)
    end
    return c
end

"""
    write_draws(path, [rng], model, method, n; block = 1000, names = nothing,
                transform = nothing, stats = false, discard_initial = 0, thinning = 1,
                initial_params = nothing, initial_state = nothing)
    write_draws(path, [rng], model, method, ensemble, n, nchains; kwargs...)

Run chains as [`foreach_draw`](@ref) does and write their kept points to the file `path`
while sampling, in the Arrow IPC streaming format, so that memory stays bounded and a
stopped run keeps its draws. Needs Arrow.jl: `using Arrow` loads this method.

Each chain collects `block` points and then appends them to the file as one record batch,
under a lock shared by the chains of an ensemble. The columns are `chain`, `iteration`
(the step of the chain at which the point was kept, counted from the start of this run),
and one column per variable, named by `names` (default `x[1]`, `x[2]`, …). With
`transform`, a matrix `A`, the columns are the rows of `A * x` instead (default names
`y[1]`, …), for polytopes whose full draws are too large to store. With `stats = true`
the statistics of each step (`AbstractMCMC.getstats`) follow as further columns. The
file's metadata records the method, `n`, `nchains`, `discard_initial`, `thinning` and the
package version.

The file is closed, with every collected point written, when the run ends or throws,
including on an interrupt. If the process is killed, the file holds every complete block
but the last one or two, which Arrow.jl writes on a background task; [`read_draws`](@ref)
reads such a file.

Pandas and PyArrow (`pyarrow.ipc.open_stream`), Polars (`pl.read_ipc_stream`) and R's
arrow package (`read_ipc_stream`) read the file too.

Returns the final state of the chain (a vector of states with an ensemble), as
[`foreach_draw`](@ref) does; with the same `rng`, the points are those of
[`sample`](@ref). `checkpoint`, `checkpoint_every` and `resume` work as for `foreach_draw`.
A resumed run writes to a new file, numbering its points after those of the checkpoints;
`read_draws([path1, path2])` reads the files as one run.
"""
function write_draws end

"""
    read_draws(path)
    read_draws(paths::AbstractVector)

Read a file written by [`write_draws`](@ref). Returns a named tuple: `chains`, one matrix
per chain with a point per column, the shape [`diagnostics`](@ref) takes; `iterations`, the
step of each point; `names`, of the rows; `stats`, one named tuple of vectors per chain
(`nothing` without them); and `metadata`, the file's metadata. Needs Arrow.jl.

A file whose run was stopped holds its chains' complete blocks, so the chains may differ
in length; `diagnostics` needs them of equal length:
`m = minimum(size.(r.chains, 2)); diagnostics([X[:, 1:m] for X in r.chains])`.

Given several files, the parts of a run resumed from checkpoints, returns them as one run,
with each point once.
"""
function read_draws end
