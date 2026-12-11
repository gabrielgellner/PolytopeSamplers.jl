# Sparse billiard walk prototypes

Prototypes for sampling food webs of 100 to 200 species (#175–#179), kept out of the package
until the design is settled. Run from the repository root:

```sh
julia --project=benchmark/sparse -t 1 benchmark/sparse/rounded_billiard.jl 100 1.5e-4 120
julia --project=benchmark/sparse -t 1 benchmark/sparse/dikin_check.jl
```

- `sparse_billiard.jl`: the billiard walk in the original variables with sparse constraint
  rows, directions projected onto the null space of the equalities, no pruning, diagonal
  scaling from a pilot run, and a heap of hit times.
- `thin_webs.jl`: thin food webs of any size. Random growth rates that are feasible lie near
  the edge of the feasible set, which makes the study's webs thin; above 60 species no draw
  in 1000 is feasible. The growth rates here move from those of a random interior point
  toward random ones and stop a fraction `ε` short of the edge (one linear program).
  `ε = 1.5e-4` matches the inscribed radius of the study's webs at 15 to 60 species, and the
  singular values of their rounding transforms.
- `rounded_billiard.jl`: the billiard walk rounded by `R = H^{-1/2}`, `H = Mᵀ diag(1/s²) M`,
  the Dikin ellipsoid at the analytic center, with slacks `s`. On food webs each inequality
  couples one (gain, loss) pair, so `H` and `R` are block diagonal; the projection onto the
  equalities uses the `S × S` matrix `(C R)(C R)ᵀ`. A reflection costs `O(n + m)`.
- `dikin_check.jl`: compares the means of `rounded_billiard.jl` with the package's dense
  billiard walk at 30 and 60 species.

## Results (Apple M5, one thread, December 2026)

Thin webs, the Dikin-rounded walk with trajectory length `2√k r`:

| Web | setup | ESS/s | steps per ESS | reflections per step |
|---|---|---|---|---|
| S = 30 (study) | 0.1 s | 146–402 | 6–17 | 192 |
| S = 60 (study) | 0.2 s | 23 | 6.9 | 835 |
| S = 100 (ε = 1.5e-4) | 1.3 s | 2.7 | 9.6 | 2 070 |
| S = 200 (ε = 1.5e-4) | 19 s | 0.077 | 11 | 8 600 |

The package's dense walk took 3.7 s of warmup and gave 1 569 ESS/s at S = 30, and 24 s and
88 ESS/s at S = 60; at S = 200 its pruning did not finish in 30 minutes. At S = 30 and 60
the means of the two agree (95% quantile of |z| 1.9).

- Steps per effective sample stay near 10 from 30 to 200 species. The cost is the
  reflections, about `k^0.85` per step at 135 µs each at S = 200.
- Diagonal scaling alone (`sparse_billiard.jl`) gave 65–98 ESS/s at S = 30; it does not
  round thin webs, whose rounding transforms have singular values spread over three orders
  of magnitude in most directions.
- Rescaling each row by the standard deviation of its slack in a pilot run made the
  rounding worse (inscribed radius 0.0003); shorter trajectories (`0.5` and `0.25` times
  `2√k r`) needed 7 and 60 times more steps per effective sample.

## Cost of a reflection

At S = 100 (m = 7644 rows) a reflection takes 18 µs: the scan for the next facet 4.9 µs
(0.64 ns per row), the rate update `Q w` 5.3 µs, the moves of the slacks and the position
about 3 µs, and the direction update `(C R)ᵀ w` the rest. Tried without gain:

- Merging the passes into one over the rows and one over the coordinates (same trajectories
  to 1e-13) was 15–35% slower, as the merged loops no longer vectorize.
- A branch-free scan (2 to 6 times slower) and `Q` stored by rows with fixed width (the same
  time; each row of `Q` has at most 2 entries).
- Bound propagation through the equalities finds 3–10% of the rows redundant (249 of 7644
  at S = 100), against 40% for the linear programs of `warmup`'s pruning.

Near a typical point about 36% of the rows lie within unit slack per unit of distance and
the mean free path is 0.073, so a scan restricted to the rows that can be reached before
the next reflection, with the slacks re-anchored every few reflections, would still visit
about a tenth of the rows: about 3 times faster at best.
