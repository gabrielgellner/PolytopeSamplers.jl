# Streaming draws to a function (#207). `sample` copies every kept point into a transition
# and stores it, and `AbstractMCMC.steps` allocates a transition per draw, so a long run
# that only reduces its draws (a histogram, a running mean) holds them all or allocates
# for each. `foreach_draw` runs the same allocation-free steps as `sample` and hands each
# kept point to a function without copying it.

"""
    foreach_draw(f, [rng], model, method, n; discard_initial = 0, thinning = 1,
                 initial_params = nothing, initial_state = nothing)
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
        f, rng::AbstractRNG, model::SamplingModel, method::PolytopeSampler, n::Integer;
        discard_initial::Integer = 0, thinning::Integer = 1, initial_params = nothing,
        initial_state = nothing,
    )
    check_draw_args(n, discard_initial, thinning)
    initial_state === nothing || initial_params === nothing ||
        throw(ArgumentError("pass initial_params or initial_state, not both"))
    c = if initial_state === nothing
        # `sample`'s first step from a new state, which `skip!` and `step!` below take
        start_state(method, model, something(initial_params, rng))
    else
        copy_state(initial_state)
    end
    return run_draws!(f, rng, c, n, discard_initial, thinning)
end

function foreach_draw(f, model::SamplingModel, method::PolytopeSampler, n::Integer; kwargs...)
    return foreach_draw(f, default_rng(), model, method, n; kwargs...)
end

function foreach_draw(
        fs::AbstractVector, rng::AbstractRNG, model::SamplingModel, method::PolytopeSampler,
        ensemble::AbstractMCMCEnsemble, n::Integer;
        discard_initial::Integer = 0, thinning::Integer = 1, initial_params = nothing,
        initial_state = nothing,
    )
    ensemble isa Union{MCMCThreads, MCMCSerial} ||
        throw(ArgumentError("foreach_draw runs chains with MCMCThreads() or MCMCSerial(); the functions of MCMCDistributed() chains would run on other processes"))
    nchains = length(fs)
    nchains >= 1 || throw(ArgumentError("fs must hold one function per chain"))
    for (name, v) in (("initial_params", initial_params), ("initial_state", initial_state))
        v === nothing || length(v) == nchains ||
            throw(ArgumentError("$name must hold one entry per chain, $nchains, got $(length(v))"))
    end
    check_draw_args(n, discard_initial, thinning)
    # AbstractMCMC's seeds for the chains of an ensemble, so that the chains are those of
    # `sample`
    seeds = rand(rng, UInt, nchains)
    chain(j) = foreach_draw(
        fs[j], seed!(copy(rng), seeds[j]), model, method, n;
        discard_initial, thinning,
        initial_params = initial_params === nothing ? nothing : initial_params[j],
        initial_state = initial_state === nothing ? nothing : initial_state[j],
    )
    ensemble isa MCMCSerial && return map(chain, 1:nchains)
    tasks = [Threads.@spawn(chain(j)) for j in 1:nchains]
    return map(fetch, tasks)
end

function foreach_draw(
        fs::AbstractVector, model::SamplingModel, method::PolytopeSampler,
        ensemble::AbstractMCMCEnsemble, n::Integer; kwargs...,
    )
    return foreach_draw(fs, default_rng(), model, method, ensemble, n; kwargs...)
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
# the first kept one.
function run_draws!(f::F, rng::AbstractRNG, c, n, discard_initial, thinning) where {F}
    skip!(rng, c, discard_initial)
    step!(rng, c)
    check_state(c)
    f(c.x)
    done = 1
    while done < n
        block = min(CHECK_EVERY, n - done)
        draws!(f, rng, c, block, thinning)
        check_state(c)
        done += block
    end
    return c
end

# `n` points, each `thinning` steps after the last, handed to `f`; allocation free when `f` is
function draws!(f::F, rng::AbstractRNG, c, n, thinning) where {F}
    for _ in 1:n
        skip!(rng, c, thinning - 1)
        step!(rng, c)
        f(c.x)
    end
    return c
end
