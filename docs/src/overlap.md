# Overlap and added constraints

[`retained_fraction`](@ref) gives the share of a polytope's volume that added constraints
keep, as a ratio of volumes with a standard error of its logarithm. [`intersect`](@ref
Base.intersect(::Polytope, ::Polytope)) gives the polytope of the points two polytopes
share. Use them to measure how much each biological constraint shrinks the feasible space
of a model, and how much two models overlap.

## Nested steps

Each step is a pair `(A, b)` of inequalities `A * x .<= b`, or a whole
[`Polytope`](@ref). The steps nest: each one's fraction is the share it keeps of what the
steps before it left, and `cumulative` is the share of the original polytope left after
each step. In the unit cube, `x₁ ≤ 1/2` keeps half, and `Σx ≤ 1/2` then keeps
`(1/2)³ / 3! / (1/2)` of that:

```@example overlap
using PolytopeSamplers, Random

cube = Polytope(zeros(3), ones(3))
r = retained_fraction(Xoshiro(3), cube, ([1.0, 0, 0], 0.5), (ones(3), 0.5))
r.fraction, r.cumulative, r.log_stderr, [0.5, 0.5^3 / 6 / 0.5]
```

The result also has `log_fraction`, the standard error of the cumulative log share
(`cumulative_log_stderr`), the number of Monte Carlo `phases` of each step, the
`polytopes` after each step and whether every ratio `converged`.

## Subset, partial overlap and empty overlap

For two polytopes `P` and `Q` over the same variables, `retained_fraction(P, Q)` is the
share of `P` inside `Q`, and `intersect(P, Q)` is the polytope of their common points, to
sample or pass to [`volume`](@ref). Linear programs find the steps that keep everything,
nothing, or only a face of the polytope, and `status` reports these cases exactly:

| `status` | meaning | `fraction` |
|---|---|---|
| `:redundant` | the step removes nothing | 1 |
| `:empty` | no point satisfies the step | 0 |
| `:lower_dimensional` | the step leaves only a face, of zero volume | 0 |
| `:partial` | the step cuts the polytope, estimated by Monte Carlo | in (0, 1) |
| `:skipped` | an earlier step left nothing | `NaN` |

```@example overlap
Q = Polytope(fill(0.5, 3), fill(1.5, 3))
far = Polytope(fill(2.0, 3), fill(3.0, 3))
retained_fraction(Xoshiro(4), cube, Q).fraction,
    retained_fraction(cube, Polytope(fill(-1.0, 3), fill(2.0, 3))).status,
    retained_fraction(cube, far).status,
    isempty(intersect(cube, far))
```

The shifted cube `Q` holds `(1/2)³ = 1/8` of `cube`.

## Food web constraints

On the [food web polytope](@ref "Example: constrained food webs"), take two constraints that
a modeller might add. Self-regulation `σ ≤ 1/2` for every species, then a conversion
efficiency of at most 0.8, `γ ≤ 0.8 λ` on each link, in place of `γ ≤ λ`:

```@setup overlap
using PolytopeSamplers: PolytopeSamplers
include(joinpath(pkgdir(PolytopeSamplers), "examples", "foodweb_study.jl"))
```

```@example overlap
rng = Xoshiro(2026)
web = generalized_cascade_network(rng, 10, 0.15)
x = pyramid_biomass(rng, web)
(; fw, P) = feasible_food_web(rng, web, x)

n = length(fw.coordinates)
index = Dict(c => k for (k, c) in enumerate(fw.coordinates))

self = [k for (k, (kind, i, j)) in enumerate(fw.coordinates) if kind === :self]
A_self = zeros(length(self), n)
for (row, k) in enumerate(self)
    A_self[row, k] = 1
end

links = [(i, j) for (kind, i, j) in fw.coordinates if kind === :loss]
A_eff = zeros(length(links), n)
for (row, (i, j)) in enumerate(links)
    A_eff[row, index[(:gain, j, i)]] = 1
    A_eff[row, index[(:loss, i, j)]] = -0.8
end

r = retained_fraction(
    Xoshiro(1), P, (A_self, fill(0.5, length(self))), (A_eff, zeros(length(links))),
)
r.status, r.fraction, r.cumulative, r.log_stderr, r.phases
```

The polytope has equalities, so the fractions are shares of the volume of the slice it lies
on. Three species have a self-regulation that can exceed 1/2, and the bound `σ ≤ 1/2`
removes 0.02% of the volume; the efficiency bound then keeps about one part in 6000 of the
rest. Fractions this small are estimated through
many phases, each with its own chains, with a standard error of about 0.07 on the log
fraction.

## Cost of small shares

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

A step that removes a cap so thin that no chain point lands in it reports a fraction of 1.
Its standard error then comes from the rule of three: with `N` effective samples and none in
the cap, the cap holds less than `3 / N` of the body with 95% confidence, and the standard
error is half of that. On the web above, `σ ≤ 1` cuts the largest self-regulation, 1.015,
and gives a fraction of 1 with a standard error of 0.002; on the unit cube, `x₁ ≤ 1 - 10⁻⁶`
gives 1 with 0.0007. Compare the step's bound with [`ranges`](@ref) to see how much of a
coordinate's range it removes.
