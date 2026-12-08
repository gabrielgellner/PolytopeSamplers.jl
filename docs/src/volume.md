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

The estimate multiplies volume ratios (multiphase Monte Carlo with cooling balls, Chalkis,
Emiris & Fisikopoulos 2023). In the rounded coordinates of the warmup, balls centered at the
warmup center shrink from the whole polytope to a ball of which 10–15% lies inside it.
Each body `K ∩ B(ρᵢ₊₁)` holds about an eighth of `K ∩ B(ρᵢ)`, so a 65-dimensional food web
polytope needs about 10 phases.

- The share of the last ball inside the polytope comes from independent uniform points of
  the ball.
- Each ratio `vol(K ∩ B(ρᵢ₊₁)) / vol(K ∩ B(ρᵢ))` comes from coordinate hit-and-run chains
  on `K ∩ B(ρᵢ)`, continued from the chains whose points chose `ρᵢ₊₁`. The ratio is the
  share of the chains' states inside `B(ρᵢ₊₁)` after each coordinate move. volesti also
  counts after each move, of a coordinate chosen at random; here the coordinates are swept
  in order. The chains lengthen until R̂ is below 1.01 and the ratio's Monte Carlo
  standard error meets its share of `error`, each round extrapolating the length from the
  last one's standard error.

The phases are independent, so the variance of the log volume is the sum of the squared
relative standard errors of the ratios. As in volesti, the share of the last ball, whose
independent points are cheap, gets `error² / 4L` of that variance for `L` phases, and the
ratios from chains split the rest.

Without rounding (`rounding = :none`), the pilot chains on a long, thin polytope have not
mixed after their 100 sweeps of burn-in, so the schedule can stop after one or two balls with
a ratio far from 1/8. On an 8-dimensional box 200 times longer in one direction, rotated, 12
runs gave z-scores with root mean square 1.66, and every one returned `converged = false`
with a warning. With the default rounding the same box gave 1.01. Keep rounding on, and do
not use an estimate with `converged = false`.

## Calibration

Over 50 seeds on a 40-dimensional cube, a 20-dimensional simplex, a 14-dimensional simplex
slice and a 60-dimensional simplex (10 phases), the z-scores of the log volume had root mean
square between 0.86 and 1.09, and 47 to 49 of the 50 estimates were within two standard
errors. The mean z-score was between -0.03 and 0.23: the logarithm of a ratio estimate is
biased by about half its squared relative error, small next to the standard error.

## Overlap and added constraints

[`retained_fraction`](@ref) gives the share of a polytope's volume that added constraints
keep, as a ratio of volumes with a standard error of its logarithm. Each step is a pair
`(A, b)` of inequalities `A * x .<= b`, or a whole [`Polytope`](@ref); the steps nest, so
a sequence of biological constraints gives the share each one keeps of what the ones before
it left. In the unit cube, `x₁ ≤ 1/2` keeps half, and `Σx ≤ 1/2` then keeps
`(1/2)³ / 3! / (1/2)` of that:

```@example volume
cube = Polytope(zeros(3), ones(3))
r = retained_fraction(Xoshiro(3), cube, ([1.0, 0, 0], 0.5), (ones(3), 0.5))
r.fraction, r.log_stderr, r.status, [0.5, 0.5^3 / 6 / 0.5]
```

For two polytopes `P` and `Q` over the same variables, `retained_fraction(P, Q)` is the
share of `P` inside `Q`, and `intersect(P, Q)` is the polytope of their common points, to
sample or pass to [`volume`](@ref). Steps that keep everything, nothing, or only a face are
found by linear programs and reported exactly:

```@example volume
Q = Polytope(fill(0.5, 3), fill(1.5, 3))
far = Polytope(fill(2.0, 3), fill(3.0, 3))
retained_fraction(Xoshiro(4), cube, Q).fraction,
    retained_fraction(cube, Polytope(fill(-1.0, 3), fill(2.0, 3))).status,
    retained_fraction(cube, far).status,
    isempty(intersect(cube, far))
```

A step that keeps a small share costs a few more phases: each inequality is lowered from
its maximum over the polytope to its right side through thresholds that each keep about a
quarter of the last body, so a share `f` takes about `log(f) / log(1/4)` phases. The cube
corner `Σx ≤ 1` of the 10-dimensional cube, `1 / 10!` of its volume, took 6 phases and
0.1 s. Each phase runs its own [`warmup`](@ref) of the body it samples, so that a thin cap
near a vertex is rounded before its chains run; pass `rounding = :barrier` to make these
warmups cheaper on large polytopes. Over 50 seeds on five cases (a square cut in half, the
cube corner, an 8-dimensional simplex vertex, two shifted 6-dimensional cubes, and three
nested steps in 4 dimensions), the z-scores of the log fraction had root mean square
between 0.92 and 1.15.

## Food webs

For [constrained food webs](@ref "Example: constrained food webs") with fixed growth rates,
the volume of the polytope of interaction strengths measures how many communities share the
equilibrium. Under a uniform prior on the growth rates and interaction strengths jointly,
each growth-rate vector is weighted by this volume.
