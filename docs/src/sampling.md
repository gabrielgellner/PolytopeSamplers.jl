# Sampling and convergence

## `sample`

[`sample`](@ref) implements the [AbstractMCMC](https://github.com/TuringLang/AbstractMCMC.jl)
interface. It takes a model (a [`Warmup`](@ref) for the uniform distribution, or a
[`Target`](@ref) for a density), a sampler and a number of points, and returns one point
per column:

```@example sampling
using PolytopeSamplers, Random

P = Polytope([0.0, 0.0], [1.0, 1.0]; A = [1.0 1.0], b = [1.0])
w = warmup(P)
X = sample(Xoshiro(1), w, BilliardWalk(), 1_000; discard_initial = 100, progress = false)
size(X)
```

- `discard_initial` drops the first steps, and `thinning` keeps every `thinning`-th point.
- Several chains run with `MCMCThreads()`, `MCMCSerial()` or `MCMCDistributed()` and come
  back as a vector of matrices.
- Passing a [`Polytope`](@ref) instead of a warmup calls `warmup` once for all chains.

```@example sampling
chains = sample(Xoshiro(1), w, BilliardWalk(), MCMCThreads(), 1_000, 4; progress = false)
length(chains), size(first(chains))
```

With [MCMCChains](https://github.com/TuringLang/MCMCChains.jl) loaded, `chain_type =
Chains` returns the chains as one `Chains` object, for its summaries, its plots with
StatsPlots and its conversion to ArviZ. Name the coordinates with `param_names`:

```@example sampling
using MCMCChains

c = sample(
    Xoshiro(1), w, BilliardWalk(), MCMCThreads(), 1_000, 4;
    chain_type = Chains, param_names = ["x₁", "x₂"], progress = false,
)
summarystats(c)
```

The `internals` section holds the statistics of each step, from `AbstractMCMC.getstats`:

| Sampler | Statistics |
|---|---|
| [`BilliardWalk`](@ref) | `n_reflections`, the reflections in the step, and `is_abandoned`, whether the trajectory reached `max_reflections` and the chain stayed put |
| [`DikinWalk`](@ref), [`VaidyaWalk`](@ref) | `is_accept`, and `acceptance_rate` so far |
| [`CRHMC`](@ref) | `is_accept`, `acceptance_rate` and `step_size` |
| [`HitAndRun`](@ref), [`CoordinateHitAndRun`](@ref) with a [`Target`](@ref) | `n_evaluations`, the log-density evaluations of the slice sampler, and `n_exhausted`, the slice updates that gave up after 200 shrinkage steps and left the point where it was |

With a [`Target`](@ref), every sampler also reports `lp`, the log density at the point.
The uniform hit-and-run methods report none.

```@example sampling
summarystats(c; sections = :internals)
```

## Diagnostics

Consecutive points of a chain are correlated, so `n` points carry less information than
`n` independent draws. [`diagnostics`](@ref) measures this for every coordinate:

```@example sampling
d = diagnostics(chains)
(; d.min_ess, d.max_rhat)
```

- `ess`: the effective sample size, the number of independent draws the chain is worth.
- `rhat`: the rank split-R̂ (Vehtari et al. 2021), which compares the chains with each
  other and with themselves, in location and in spread; values above 1.01 mean the chains
  have not converged.
- `mean`, `std` and their Monte Carlo standard errors `mcse_mean`, `mcse_std`: report
  estimates with these as error bars.

R̂ needs several chains that start in different places. [`sample`](@ref) starts each chain
at a uniform random point of the largest ball around the warmup center inside the
polytope, or at the point given by `initial_params` (one per chain with an ensemble). A
single chain can look converged while it has explored only part of the polytope, so run at
least four.

## Tables

[`drawtable`](@ref) turns chains into a table with the columns `chain`, `iteration` and
one per variable, and [`summarytable`](@ref) turns the results of `diagnostics` into one
row per variable. Both return a named tuple of vectors, which every Tables.jl sink takes:
`CSV.write`, `Arrow.write`, `DataFrame`, DuckDB. `long = true` gives one row per point and
variable (`chain`, `iteration`, `variable`, `value`), for plotting and grouped summaries.

```@example sampling
t = drawtable(chains; names = ["x₁", "x₂"])
keys(t), length(t.chain)
```

```@example sampling
summarytable(diagnostics(chains); names = ["x₁", "x₂"])
```

## Sampling until converged

[`sample_until_converged`](@ref) automates the usual protocol: run several chains, discard
the first half as burn-in, and lengthen them until the targets are met. Each round sets
the length from the effective samples per point of the last round, and slowly mixing
chains are thinned so that they keep at most about 20 points per effective sample.

```@example sampling
r = sample_until_converged(Xoshiro(2), w, CoordinateHitAndRun(); target_ess = 2_000)
(; r.converged, r.n, r.thinning, r.diagnostics.min_ess, r.diagnostics.max_rhat)
```

Chains start at random points of the largest ball around the warmup center inside the
polytope, each with its own random number generator seeded from `rng`, so the result does
not depend on the number of threads. When the chains have not converged by `max_n`
points, `converged` is `false` and a warning is logged.

[`mmcs`](@ref) runs multiphase Monte Carlo sampling: a one-program warmup with rounding from
samples, then billiard-walk chains until convergence.

## What R̂ catches

R̂ is the check against chains that have not mixed. In the stress tests, chains started near
the corners of a 49-dimensional simplex had R̂ above 1.05 after 100 steps for every method,
and every run that reached R̂ below 1.01 had means and standard deviations within their
standard errors of the exact values. A run that stops at `max_n` with R̂ above 1.01 should
not be used.

R̂ of each coordinate can miss chains that disagree along a direction such as `x₁ - x₂`
that is narrow compared with the coordinates' ranges. `diagnostics(chains; multivariate =
true)` adds the multivariate R̂ of Brooks & Gelman (1998), the largest R̂ of any linear
combination of the coordinates.

The multivariate R̂ grows with the number of coordinates even when the chains agree, as the
eight half-chain means of four chains estimate a covariance in every direction. For 4 chains
of 1000 independent normal draws it was 1.006 in 10 dimensions, 1.025 in 50 and 1.087 in 200.
`diagnostics` also returns `multivariate_rhat_iid`, its mean for independent draws with the
same dimension, chain length and ESS, which was within 0.002 of those values.
`sample_until_converged(...; multivariate = true)` runs until the multivariate R̂ exceeds
that reference by less than `max_rhat - 1`:

```@example sampling
r = sample_until_converged(Xoshiro(2), w, CoordinateHitAndRun(); multivariate = true)
r.diagnostics.multivariate_rhat, r.diagnostics.multivariate_rhat_iid
```

Two of four chains shifted by 0.3 standard deviations along one direction of 200 exceed the
reference by more than 0.01 (50 of 50 seeds), while every coordinate's R̂ stays below 1.01.
On a 282-variable food web the billiard walk ran to 8000 points per chain with this rule,
against 2000 for the coordinates' R̂ alone, whose chains exceeded the reference by 0.057.

## Streaming draws to a function

`sample` stores every kept point, and `AbstractMCMC.steps` allocates a transition for each.
A run that only needs summaries of its draws, such as a histogram of a few linear functions
of the variables, can instead hand each point to a function with [`foreach_draw`](@ref).
It takes the steps of `sample`, so the same `rng` gives the same points. The steps allocate
nothing, and the run stores nothing beyond what the function keeps, so its length is
bounded by time alone.

The function receives the chain's own buffer, overwritten by the next step: reduce it, or
`copy` it to keep it. With `MCMCThreads()`, pass one function per chain. Each runs on its
chain's task only, so it needs no lock, and the results are merged after the run. Here
four chains count the draws of `x₁ + x₂` and `x₁ - x₂` in a 20 × 20 grid of bins:

```@example sampling
edges_sum, edges_diff = range(0, 1; length = 21), range(-1, 1; length = 21)
bin(e, v) = clamp(searchsortedlast(e, v), 1, length(e) - 1)
counts = [zeros(Int, 20, 20) for _ in 1:4]
count_draw(H) = x -> (H[bin(edges_sum, x[1] + x[2]), bin(edges_diff, x[1] - x[2])] += 1)
states = foreach_draw(count_draw.(counts), Xoshiro(1), w, BilliardWalk(), MCMCThreads(), 100_000)
H = sum(counts)
sum(H), count(>(0), H)
```

`foreach_draw` returns the final state of each chain; passing these states as
`initial_state` to `foreach_draw` or `sample` continues the chains.

## Online summaries

[`OnlineSummary`](@ref) keeps running means and variances of the variables, or of linear
functions of them, and batch means from which [`diagnostics`](@ref) estimates the ESS and
the Monte Carlo standard error, in memory that does not grow with the run.
[`DrawHistogram`](@ref) counts one or two linear functions in fixed bins; bins spaced
evenly in a logarithm give densities over many orders of magnitude. Both update without
allocating when passed to `foreach_draw`, one per chain:

```@example sampling
summaries = [OnlineSummary(2) for _ in 1:4]
foreach_draw(summaries, Xoshiro(1), w, BilliardWalk(), MCMCThreads(), 50_000)
d = diagnostics(summaries)
d.mean, d.min_ess, d.max_rhat
```

The standard error comes from lugsail batch means (Vats & Flegal 2022), which cancel the
bias of plain batch means when batches span only a few autocorrelation times. On the
stored chains of three samplers on a 10-dimensional simplex (four chains of 20 000 points,
50 seeds each), the online means and standard deviations equalled those of the
stored-chain `diagnostics`, and for 90% of the coordinates the online ESS was 0.77 to 1.39
times `diagnostics(chains; kind = :basic)`, the ESS of the mean from the autocorrelation
sum.
R̂ is that of Gelman & Rubin (1992) from the chains' means and variances.

[`summarize_until_converged`](@ref) runs chains until their summaries converge, without
storing draws. After a burn-in of `n` points, the chains run in rounds of `n`, `2n`, `4n`,
… points, so each round is the second half of the chains so far, and the summaries of the
two halves of each round give a split R̂:

```@example sampling
A = [1.0 1.0; 1.0 -1.0] # x₁ + x₂ and x₁ - x₂
r = summarize_until_converged(
    Xoshiro(1), w, BilliardWalk(); functions = A, target_ess = 2_000,
    accumulators = () -> DrawHistogram([1.0, 1.0], 0:0.05:1),
)
r.n, r.diagnostics.min_ess, sum(h -> sum(h.counts), r.accumulators)
```

## Writing draws to disk

[`write_draws`](@ref) runs chains as `foreach_draw` does and appends their points to a file
in blocks while sampling, so that a run longer than memory allows keeps every draw, and a
stopped run keeps the blocks written before it stopped. It needs Arrow.jl, and writes the
Arrow IPC streaming format, one record batch per block. [`read_draws`](@ref) reads the file
back into one matrix per chain, the shape [`diagnostics`](@ref) takes:

```@example sampling
using Arrow

path = joinpath(mktempdir(), "draws.arrow")
write_draws(path, Xoshiro(1), w, BilliardWalk(), MCMCThreads(), 10_000, 4; block = 1_000)
r = read_draws(path)
diagnostics(r.chains).min_ess
```

On a 120-dimensional polytope, writing 200 000 points of a coordinate hit-and-run chain
took 4% longer than streaming them to a function that discards them, and gave a 187 MiB
file. A run killed with `kill -9` read back to its last block but one.

- `transform = A` writes the rows of `A * x` instead of `x`, for polytopes whose full draws
  are too large to store; `names` names the columns.
- `stats = true` adds the statistics of each step.
- The file's metadata records the method, the run's lengths and the package version.

Python, R and other tools read the file directly: `pyarrow.ipc.open_stream(path)`,
`polars.read_ipc_stream(path)`, or `arrow::read_ipc_stream(path)` in R. Polars also
converts it to Parquet for archiving:
`polars.read_ipc_stream(path).write_parquet("draws.parquet")`.

## Archiving runs

Parquet suits keeping finished runs: it compresses by column and every data tool reads it.
[`write_archive`](@ref) writes chains to a Parquet file, one row group per chain, with
metadata to check and reproduce the run: your own entries (the method, seeds, thinning),
the package and Julia versions, the smallest ESS and largest R̂, and, given the model, the
polytope's sizes, a SHA-256 of its constraints ([`PolytopeSamplers.constraint_hash`](@ref))
and the warmup's dimension and rounding. It needs Parquet2.jl. [`read_archive`](@ref)
reads the chains back and, given a polytope, checks that the archive comes from it:

```@example sampling
using Parquet2

archive = joinpath(mktempdir(), "run.parquet")
write_archive(archive, r.chains; model = w, r.metadata)
a = read_archive(archive; model = P)
a.metadata["polytope_sha256"] == PolytopeSamplers.constraint_hash(P)
```

The Arrow stream of a long run converts when the run ends, as above:
`write_archive(parquet_path, r.chains; r.names, r.iterations, r.stats, model, r.metadata)`
with `r = read_draws(arrow_path)`.

## Checkpoints and saved warmups

A run of hours or days survives interruption with checkpoints. `checkpoint = dir` makes
[`foreach_draw`](@ref) and [`write_draws`](@ref) save each chain's state and random number
generator to `dir` every `checkpoint_every` kept points, through a temporary file and a
rename, so a crash during the write leaves the last checkpoint. `resume = dir`, with the
same arguments otherwise, continues the chains, and the points then equal those of an
uninterrupted run:

```@example sampling
dir = mktempdir()
first_part = joinpath(dir, "part1.arrow")
write_draws(first_part, Xoshiro(1), w, BilliardWalk(), MCMCThreads(), 5_000, 4; checkpoint = dir, checkpoint_every = 1_000)
# `resume` continues the chains into a new file; here it also extends them to 10 000 points
second_part = joinpath(dir, "part2.arrow")
write_draws(second_part, Xoshiro(1), w, BilliardWalk(), MCMCThreads(), 10_000, 4; resume = dir)
r = read_draws([first_part, second_part])
size.(r.chains)
```

[`save_warmup`](@ref) and [`load_warmup`](@ref) keep the warmup of a large polytope, whose
linear programs and rounding can take minutes, for later runs; `load_warmup(path;
polytope = P)` checks that the file belongs to `P`. Checkpoints and warmups are files of
Julia's Serialization standard library, read by the same versions of Julia and
PolytopeSamplers.
