# Choosing a sampler

Use [`BilliardWalk`](@ref), the default for the uniform distribution, and
[`CoordinateHitAndRun`](@ref), the default for a density. Coordinate hit-and-run is also
faster for the uniform distribution on simplices and on small polytopes with many
constraints. [`CRHMC`](@ref) was slower than coordinate hit-and-run on every density
tried, but converges from corners where the others stall (see Robustness). The other
methods are independent checks. The tables below give the measurements behind this
advice; all ran on one thread of a 10-core Apple machine, on rounded polytopes, and
`just bench` (`benchmark/speed.jl`) regenerates them.

| Sampler | Moves per step | Uniform | Densities | Use it for |
|---|---|---|---|---|
| [`BilliardWalk`](@ref) | a trajectory reflecting off facets | yes | no | the default for the uniform distribution |
| [`CoordinateHitAndRun`](@ref) | `k` moves, one per coordinate (CHRR) | yes | exact or slice sampling | the default for densities; simplices |
| [`HitAndRun`](@ref) | one move along a random direction | yes | exact or slice sampling | a simple reference |
| [`CRHMC`](@ref) | Hamiltonian dynamics in the barrier metric | yes | needs the gradient | smooth densities; corners |
| [`DikinWalk`](@ref), [`VaidyaWalk`](@ref) | a Metropolis-filtered barrier step | yes | yes | independent checks; no rounding |
| [`ACHR`](@ref) | direction from the running mean | yes | no | comparison with COBRA Toolbox results |

A step of `CoordinateHitAndRun` sweeps all `k` coordinates, while a step of `HitAndRun` is
one move, as in volesti, hops and the COBRA Toolbox. The two cost about the same per step,
but `HitAndRun` needs about `k` times as many steps, so the same `n`, `max_n` or `thinning`
does not give the two the same amount of mixing.

## Speed

Effective samples per second of the uniform distribution, from 4 chains run long enough
for about 400 effective samples or 60 s (`random` polytopes have unit normals drawn at
random at distances 1 to 2 from the origin; blank where a run takes too long):

| Polytope | Billiard | CHRR | HitAndRun | CRHMC | Dikin |
|---|---|---|---|---|---|
| simplex, 10 dimensions | 208 052 | 333 323 | 8 853 | 6 248 | 1 047 |
| simplex, 80 dimensions | 8 286 | 26 610 | 40 | 122 | 2 |
| random, 100 dimensions, 500 constraints | 4 193 | 972 | 31 | 21 | 0.2 |
| random, 200 dimensions, 1000 constraints | 1 102 | 136 | 1 | | |
| random, 10 dimensions, 100 constraints | 152 386 | 319 081 | 36 790 | 1 952 | 320 |
| random, 10 dimensions, 2000 constraints | 19 855 | 111 231 | 12 087 | 55 | 11 |
| food web, 15 species (65 dimensions) | 10 597 | 9 006 | 56 | 191 | 4 |
| food web, 30 species (264 dimensions) | 1 315 | 687 | 0.1 | | |

The billiard walk is fastest on food webs and in more than about 100 dimensions;
coordinate hit-and-run is faster on simplices and on low-dimensional polytopes with many
constraints. The Vaidya walk was about half as fast as the Dikin walk, and ACHR between
hit-and-run and coordinate hit-and-run on simplices but 1000 times slower than the billiard
walk on the 15-species food web.

For densities, coordinate hit-and-run, the default for a [`Target`](@ref), was the fastest on
every target tried, 13 to 600 times faster than hit-and-run:

| Target | HitAndRun | CHRR | CRHMC | Dikin |
|---|---|---|---|---|
| correlated Gaussian on the 20-cube | 8 269 | 172 821 | 1 816 | 170 |
| exponential on the 20-simplex | 771 | 105 769 | 2 519 | 174 |
| least squares, 3 rows, on the 20-cube | 1 253 | 20 295 | 437 | 84 |
| Dirichlet(2) on the 10-simplex | 22 295 | 241 246 | 10 129 | 3 172 |
| Gaussian on the 15-species food web | 7 | 4 369 | 173 | 6 |

Steps per effective sample as the dimension grows from 10 to 80 (simplices; for
coordinate hit-and-run, coordinate moves):

| Sampler | Cost per effective sample | Growth |
|---|---|---|
| [`BilliardWalk`](@ref) | 3.9 → 6.9 steps | `k^0.26` |
| [`CRHMC`](@ref) | 14 → 23 steps | `k^0.23`, but a step factors a `k × k` matrix |
| [`CoordinateHitAndRun`](@ref) | 25 → 434 moves | `k^1.4` (`k²` on the cubes of `test/stress.jl`, as published) |
| [`DikinWalk`](@ref) | 664 → 6190 steps | `k^1.1` |
| [`HitAndRun`](@ref) | 88 → 6140 steps | `k^2.1` |

Before 0.9 these tables overstated the effective samples of the slowly mixing samplers
(hit-and-run, the barrier walks, ACHR) by up to 100 times: the effective sample size
stopped its autocorrelation sum at lag 250 (#159), so chains with R̂ above 1.2 reported
hundreds of effective samples.

## Large food webs

Time and peak memory of each step on food webs of `S` species from
`examples/foodweb_study.jl`, with connectance 0.15 (`just bench-scaling`, one thread, each
step in its own process, stopped after 30 minutes or 12 GB). Up to 60 species the growth
rates are drawn until the polytope is nonempty, as in the study; above 60 species no draw
in 1000 gave one, so the growth rates are those of a random point of the polytope. Peak
memory includes 1.1 GB for Julia and the package.

| S | variables | inequalities | dimension k | dense G (MB) | dense G Gᵀ (MB) |
|---|---|---|---|---|---|
| 15 | 80 | 34 | 65 | 0.04 | 0.05 |
| 30 | 294 | 134 | 264 | 0.61 | 0.66 |
| 60 | 1 160 | 552 | 1 100 | 10 | 11 |
| 100 | 3 077 | 1 490 | 2 977 | 111 | 174 |

| S | pruning | slice | ellipsoid rounding | barrier rounding | sample rounding |
|---|---|---|---|---|---|
| 15 | 0.06 s | 0.004 s, 1.2 GB | 0.009 s, 1.2 GB | 0.004 s, 1.2 GB | 0.17 s, 1.2 GB |
| 30 | 0.42 s | 0.025 s, 1.2 GB | 0.29 s, 1.2 GB | 0.059 s, 1.2 GB | 7.5 s, 1.3 GB |
| 60 | 3.7 s | 0.49 s, 1.4 GB | 35 s, 1.9 GB | 2.1 s, 1.4 GB | 441 s, 2.4 GB |
| 100 | 36 s | 11 s, 2.3 GB | 384 s, 3.6 GB | 29 s, 2.7 GB | > 30 min |
| 200 | > 30 min | | | | |

Effective samples per second after ellipsoid rounding, with R̂ where it was above 1.01 after
60 s of sampling, and the time of [`ranges`](@ref) and [`volume`](@ref):

| S | Billiard | CHRR | CRHMC | ranges | volume |
|---|---|---|---|---|---|
| 15 | 16 949 | 10 587 | 279 | 0.06 s | 0.31 s |
| 30 | 1 569 | 456 | 1.2 (R̂ 1.31) | 0.26 s | 50 s |
| 60 | 88 | 14 | 0.08 (R̂ 5.4) | 2.8 s | > 30 min |
| 100 | 6.8 | 1.6 (R̂ 1.06) | > 30 min | 20 s | > 30 min |

Sampling used at most 3 GB. Time limits the size of web the package handles before memory
does: at 200 species the linear programs that prune redundant constraints took more than 30
minutes, and at 100 species the billiard walk needs about 2.5 minutes per 1000 effective
samples. CRHMC is practical up to about 30 species. The `volume` column used cooling balls;
cooling Gaussians, the default from 100 dimensions since 0.11, took 30 s at 30 species and
28 minutes at 60 (see [Volume](@ref)).

[`sparse_warmup`](@ref) skips pruning and the dense rounding. It solves one linear program,
finds the analytic center by Newton steps and rounds by the Dikin ellipsoid there, so the
constraint matrices stay sparse. The billiard walk and CRHMC then move in all the
variables, the billiard walk with directions projected onto the equalities and CRHMC with
the barrier metric of each block of variables and a dense factor of the `p × p` matrix of
the `p` equalities. It needs every variable bounded. Inequalities that hold with equality over the polytope
are found by linear programs, as in `warmup`, and the variables they fix or tie to another
leave the problem. Above 60 species the webs of this table are thinner than those above: their
growth rates stop 1.5 × 10⁻⁴ short of the edge of the feasible set, which matches the
inscribed radius of the drawn webs at 15 to 60 species (`just bench-sparse`, one thread, 4
chains of up to 10 minutes):

| S | variables | dimension k | sparse_warmup | sampler | ESS/s | R̂ | steps per ESS | time per step | peak memory |
|---|---|---|---|---|---|---|---|---|---|
| 30 | 294 | 264 | 0.009 s | BilliardWalk | 378 | 1.01 | 7 | 0.4 ms | 1.2 GB |
| 30 | 294 | 264 | 0.009 s | CRHMC | 61 | 1.00 | 125 | 0.14 ms | 1.2 GB |
| 60 | 1 160 | 1 100 | 0.067 s | BilliardWalk | 23 | 1.00 | 8 | 5.6 ms | 1.5 GB |
| 60 | 1 160 | 1 100 | 0.067 s | CRHMC | 13 | 1.00 | 135 | 0.71 ms | 1.6 GB |
| 100 | 3 077 | 2 977 | 0.42 s | BilliardWalk | 3.2 | 1.01 | 8 | 41 ms | 1.7 GB |
| 100 | 3 077 | 2 977 | 0.42 s | CRHMC | 3.7 | 1.00 | 181 | 1.8 ms | 1.7 GB |
| 200 | 12 341 | 12 141 | 9.7 s | BilliardWalk | 0.085 | 1.02 | 10 | 1100 ms | 2.1 GB |
| 200 | 12 341 | 12 141 | 9.7 s | CRHMC | 0.33 | 1.04 | 531 | 7.3 ms | 2.1 GB |

The billiard walk needs about 10 steps per effective sample at every size, and each step
grows longer with the web: at 200 species a step makes about 8600 reflections. CRHMC needs
125 to 531 steps per effective sample in these runs, and its steps grow more slowly, from
0.14 ms to 7.3 ms. The two tie at 100 species, and at 200 species CRHMC gives about 4 times
the effective samples per second; the effective sample sizes of 10-minute runs vary at that
size, and an earlier run gave 5 times (0.45 ESS/s). Its chains at 200 species reached R̂ 1.04 in 10 minutes and
1.005 in 40, with 229 steps per effective sample; at 30 species a longer run needed 71. Less
than 0.1% of its integrations at 200 species failed. At 100 species the means of its 3077
variables differed from the billiard walk's by z-scores with root mean square 1.01, and 8
exceeded 3, as chance predicts. Use `sparse_warmup` above about 1000 variables, where
`warmup` spends minutes on pruning and rounding, with the billiard walk up to about 3000
variables and CRHMC above; below 1000 variables, `warmup` with the billiard walk samples faster.

[`ranges`](@ref) solves its `2n` linear programs in one task per thread. On the webs of this
table it took 19 s at 100 species and 13 minutes at 200 on one thread, and 5.8 s and
4.8 minutes on four.

## Robustness

- **Corners.** From starting points near the corners of a 49-dimensional simplex, the
  billiard walk converged in 1000 steps and CRHMC in 10 000; hit-and-run, CHRR, ACHR and the
  barrier walks had not converged after 10 000.
- **Vertices.** A CHRR chain started exactly at a vertex of a simplex never moves, as no
  coordinate axis points into the polytope there. The samplers start chains in the
  interior.
- **Rounding.** Without rounding, the billiard walk, hit-and-run and CHRR stall on long thin
  polytopes, and CRHMC's metric becomes too ill-conditioned for double precision near
  facets. The Dikin and Vaidya walks behave the same with or without rounding. Keep the
  default rounding.
- **ACHR** is only approximately Markov: its directions depend on the history of the chain.

## Parameters

- [`BilliardWalk`](@ref)`(; trajectory_length, max_reflections)`: the mean trajectory length
  defaults to `2√k r` for inscribed radius `r` (about 1 after rounding).
- [`CoordinateHitAndRun`](@ref)`(; moves, scan)`: moves per step (default `k`) and the order
  of coordinates (`:cyclic`, the default, or `:random`).
- [`DikinWalk`](@ref)`(; r)`, [`VaidyaWalk`](@ref)`(; r)`: the proposal radius, 0.5 and 0.7 by
  default, giving acceptance rates of 0.5 to 0.65.
- [`CRHMC`](@ref)`(; initial_step_size, effective_step_size, max_ode_steps, implicit_tol)`:
  the step size adapts by itself.
