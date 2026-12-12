# Volume

[`volume`](@ref) estimates the volume of a polytope with a standard error. For a polytope
with equalities it gives the volume of the slice the polytope lies on, in that slice's own
dimension: the simplex `x ≥ 0, Σx = 1` in 3 variables has area `√3 / 2`.

```@example volume
using PolytopeSamplers, Random

P = Polytope(zeros(3), ones(3); C = ones(1, 3), d = [1.0])
v = volume(Xoshiro(1), P)
v.volume, v.log_stderr, sqrt(3) / 2
```

`log_stderr` is the standard error of `log_volume`, close to the relative standard error of
`volume`. Volumes in high dimensions under- or overflow, so work with `log_volume`:

```@example volume
cube = Polytope(zeros(50), fill(2.0, 50))
v = volume(Xoshiro(2), cube; error = 0.05)
v.log_volume, v.log_stderr, 50 * log(2)
```

## Method

The estimate multiplies ratios (multiphase Monte Carlo), each estimated from coordinate
hit-and-run chains in the rounded coordinates of the warmup. `cooling` picks the sequence
of bodies or densities that leads from a simple shape to the polytope `K`:

- `:balls` (Chalkis, Emiris & Fisikopoulos 2023): balls centered at the warmup center
  shrink from the whole polytope to a ball of which 10–15% lies inside it, each body
  `K ∩ B(ρᵢ₊₁)` holding about an eighth of `K ∩ B(ρᵢ)`. The number of phases grows about
  in proportion to the dimension.
- `:gaussians` (Cousins & Vempala 2016): Gaussians `exp(-aᵢ |z|²)` centered there flatten
  from one with 40–60% of its mass inside `K` to the uniform distribution (`a = 0`). The
  number of phases grows about as the square root of the dimension.
- `:auto`, the default, takes balls below 100 dimensions and Gaussians from 100 up.

| polytope | dimension | balls | Gaussians |
|---|---|---|---|
| simplex | 60 | 0.43 s | 0.65 s |
| simplex | 100 | 2.3 s | 1.9 s |
| simplex | 200 | 23 s | 11 s |
| cube | 200 | 14 s | 9.6 s |
| food web, 30 species | 264 | 61 phases, 70 s | 40 phases, 30 s |
| food web, 60 species | 1100 | schedule unfinished after 25 min | 88 phases, 28 min |

With balls:

- The share of the last ball inside the polytope comes from independent uniform points of
  the ball.
- Each ratio `vol(K ∩ B(ρᵢ₊₁)) / vol(K ∩ B(ρᵢ))` comes from chains on `K ∩ B(ρᵢ)`,
  continued from the chains whose points chose `ρᵢ₊₁`. The ratio is the share of the
  chains' states inside `B(ρᵢ₊₁)` after each coordinate move. volesti also counts after
  each move, of a coordinate chosen at random; here the coordinates are swept in order.

With Gaussians:

- The integral of the first Gaussian over `K` is its integral over all of space,
  `(π / a₀)^(k/2)`, times the share of its independent points inside `K`.
- Each ratio of integrals is the mean of `exp((aᵢ - aᵢ₊₁) |z|²)` over chains on the
  Gaussian of `aᵢ`, whose coordinate moves draw from a truncated normal. Each next
  coefficient is the smallest that keeps the relative variance of this ratio below 0.5 at
  the points of the chains, which continue from the last Gaussian's. volesti's bound of 2
  took steps whose variance the chains' points underestimated: over 50 seeds the log volume
  of 20- and 60-dimensional simplices came out low by 0.6 to 0.7 standard errors on
  average.

In both, the chains lengthen until R̂ is below 1.01 and the ratio's Monte Carlo standard
error meets its share of `error`, each round extrapolating the length from the last one's
standard error. The phases are independent, so the variance of the log volume is the sum of
the squared relative standard errors of the ratios. As in volesti, the share from
independent points, which are cheap, gets `error² / 4L` of that variance for `L` phases,
and the ratios from chains split the rest.

Without rounding (`rounding = :none`), the pilot chains on a long, thin polytope have not
mixed after their 100 sweeps of burn-in, so the ball schedule can stop after one or two
balls with a ratio far from 1/8. On an 8-dimensional box 200 times longer in one direction,
rotated, 12 runs gave z-scores with root mean square 1.66, and every one returned
`converged = false` with a warning. With the default rounding the same box gave 1.01. Keep
rounding on, and do not use an estimate with `converged = false`.

## Calibration

Over 50 seeds on a 40-dimensional cube, a 20-dimensional simplex, a 14-dimensional simplex
slice and a 60-dimensional simplex, the z-scores of the log volume had root mean square
between 0.86 and 1.09 with balls and between 0.79 and 1.14 with Gaussians, and 46 to 50 of
the 50 estimates were within two standard errors. The mean z-score was between -0.13 and
0.23: the logarithm of a ratio estimate is biased by about half its squared relative error,
small next to the standard error. `test/stress.jl` repeats these runs.

## Overlap of polytopes

[Overlap and added constraints](@ref) measures the share of a polytope's volume that added
constraints keep, and the overlap of two polytopes, with the ratio estimates of this page.

## Food webs

For [constrained food webs](@ref "Example: constrained food webs") with fixed growth rates,
the volume of the polytope of interaction strengths measures how many communities share the
equilibrium. Under a uniform prior on the growth rates and interaction strengths jointly,
each growth-rate vector is weighted by this volume.
