# Parallel sampling

Start Julia with threads (`julia --threads=auto`), and two kinds of work run in parallel.

## Chains

[`sample_until_converged`](@ref), [`mmcs`](@ref) and `sample(..., MCMCThreads(), n, nchains)`
run each chain on its own thread. Each chain has its own random number generator seeded
from `rng`, so the result is the same for any number of threads. Billiard-walk chains on
one [`Warmup`](@ref) share one copy of the `m × m` matrix `G Gᵀ`; ACHR chains share the
extreme points.

## Many polytopes

[`warmup`](@ref) builds its own JuMP model, every function takes an explicit `rng`, and a
[`Warmup`](@ref) is read-only while sampling, so `Threads.@threads` over independent
problems is safe:

```julia
using LinearAlgebra: BLAS
BLAS.set_num_threads(1)  # threads already keep every core busy

results = Vector{Float64}(undef, N)
Threads.@threads for i in 1:N
    rng = Xoshiro(100 + i)            # one generator per problem
    P = make_polytope(rng, i)
    r = sample_until_converged(rng, warmup(rng, P); target_ess = 1_000)
    results[i] = summarize(r)
end
```

`examples/foodweb_replicates.jl` in the repository runs 80 food webs this way.

## Measured speedups

On a 10-core Apple machine (4 performance and 6 efficiency cores):

| Work | 1 thread | 4 threads | 10 threads |
|---|---|---|---|
| 80 food web replicates (15 species, to 1000 ESS each) | 54.4 s | 15.3 s | 10.4 s |
| 4 billiard chains of 4000 steps, 200 dimensions | 5.3 s | 1.6 s | |

Chains in one run gain little beyond the number of performance cores, as the slowest
chain sets the time; batches of independent problems keep gaining.

## Long runs and the number of chains

On machines with performance and efficiency cores, such as Apple silicon, chains on
efficiency cores run slower, and a run of parallel chains ends with its slowest chain.
`sysctl hw.perflevel0.physicalcpu hw.perflevel1.physicalcpu` gives the two counts on macOS.
Two choices keep the fast cores busy:

- as many chains as performance cores, when the chains are long;
- many shorter chains, more than the threads: with `MCMCThreads()` the chains beyond the
  number of threads wait, and each starts when a thread finishes its chain, so threads that
  run fast take more chains. R̂ and the pooled ESS work with any number of chains.

`progress = true` in [`foreach_draw`](@ref), [`write_draws`](@ref) and
[`summarize_until_converged`](@ref) logs each chain's steps per second, which shows the
difference between the cores, and the time left, set by the slowest chain.
[`summarize_until_converged`](@ref) also logs the effective draws per second of each round,
the number to compare samplers and settings by. Reports go through Julia's logging
system, so a run in the background writes them to its log:

```julia
using Logging
open("run.log", "w") do io
    with_logger(SimpleLogger(io)) do
        write_draws("run.arrow", Xoshiro(1), w, BilliardWalk(), MCMCThreads(), 10^8, 8;
                    progress = 60, checkpoint = "checkpoints")
    end
end
```
