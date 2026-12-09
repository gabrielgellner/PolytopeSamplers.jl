# Coming from limSolve

The R packages LIM and limSolve (Soetaert, Van den Meersche & van Oevelen 2009) read linear
inverse models of food webs and sample their flows. This package reads the same files and
offers each of the limSolve functions that food-web studies use, with convergence
diagnostics and faster samplers.

| limSolve | PolytopeSamplers |
|---|---|
| `Setup(file)` (LIM) | [`LIM.read`](@ref), then [`Polytope(m)`](@ref Polytope(::LIM.Model)) |
| `xsample(E, F, G, H)` | [`sample_until_converged`](@ref) on [`warmup`](@ref)`(P)` |
| `xsample(A = A, B = B, sdB = sd, …)` | [`LeastSquaresTarget`](@ref)`(P, A, B; sd)` |
| `xranges` | [`ranges`](@ref)`(P)` |
| `varranges` | [`ranges`](@ref)`(P, EqA)`, or [`LIM.variable_ranges`](@ref) for a file's variables |
| `varsample` | [`LIM.variable`](@ref)`(m, name, X)` |
| (no equivalent) | [`projection`](@ref)`(P, A)`: the exact region of two variables, or sums of them ([`LIM.variable_matrix`](@ref)) |
| `ldei` (parsimonious solution) | [`least_distance`](@ref)`(P)` |

## A model from a LIM file

```@example limsolve
using PolytopeSamplers, Random

m = LIM.read(IOBuffer("""
## STOCKS
Phy
Zoo
## END STOCKS
## EXTERNALS
CO2
Out
## END EXTERNALS
## FLOWS
GPP:     CO2 -> Phy
PhyResp: Phy -> CO2
PhyOut:  Phy -> Out
Grazing: Phy -> Zoo
ZooResp: Zoo -> CO2
ZooOut:  Zoo -> Out
## END FLOWS
## VARIABLES
NPP = GPP - PhyResp
## END VARIABLES
## EQUALITIES
GPP = 100
## END EQUALITIES
## INEQUALITIES
PhyResp = [0.1, 0.3] * GPP
ZooResp = 0.6 * Grazing
## END INEQUALITIES
"""))
P = Polytope(m)
r = sample_until_converged(Xoshiro(1), warmup(Xoshiro(1), P); target_ess = 1_000)
r.diagnostics.min_ess, r.diagnostics.max_rhat
```

The ranges of the flows and of the variables, and the parsimonious solution:

```@example limsolve
ranges(P)
```

```@example limsolve
LIM.variable_ranges(m), round.(least_distance(P); digits = 3)
```

`sample_until_converged` runs several chains until every flow has the requested effective
sample size and R̂ is below 1.01, and reports both; `xsample` returns one chain of a fixed
length without diagnostics. See [Sampling and convergence](@ref).

## The default jump length of `xsample` biases its samples

`xsample`'s default sampler, the mirror walk (Van den Meersche, Soetaert & Van Oevelen
2009), proposes a Gaussian step `rnorm(k, q, jmp)` in the coordinates `q` of the null space
of the equalities, reflects it off every facet it crosses, and accepts it. With one jump
length for every coordinate the reflected proposal is symmetric and the walk samples the
uniform distribution: it is then a billiard walk with a random trajectory length, like
[`BilliardWalk`](@ref). In limSolve 2.0.3, when `jmp` is not given, `xsample` sets a
different jump length for each coordinate, a fifth of the coordinate's range
(`automatedjump` in `xsample.R`). The reflections are made in the Euclidean metric, so the
reflected proposal is then no longer symmetric, and the walk, which accepts every step,
samples a different distribution.

On the triangle `x ≥ 0`, `y ≥ 0`, `x/10 + y ≤ 1`, whose uniform distribution has mean
`(10/3, 1/3)`, a port of the R function with the default jump lengths `(2, 0.2)` gave the
mean `(4.96, 0.223)` over 2 million steps, hundreds of Monte Carlo standard errors from the
exact value; with the jump length `0.5` in both coordinates it gave `(3.324, 0.334)`. On a
food web of 15 species, 45 of the 80 flow means differed from those of [`BilliardWalk`](@ref)
by more than 5 standard errors with the default jump lengths, and none did with a single
jump length.

With limSolve, pass a single number as `jmp`, which `rnorm` uses for every coordinate. Older
versions of limSolve had the single default `jmp = 0.1`. The other defaults of `xsample`
also matter: it discards no burn-in unless `burninlength` is given, keeps its starting
point, a point on the boundary from `lsei`, as the first sample, and reports no convergence
diagnostics, so run several chains and check R̂ on the results.

Soetaert, K., Van den Meersche, K. & van Oevelen, D. (2009). limSolve: Solving linear inverse
models. R package. <https://CRAN.R-project.org/package=limSolve>

Van den Meersche, K., Soetaert, K. & Van Oevelen, D. (2009). xsample(): an R function for
sampling linear inverse problems. Journal of Statistical Software 30, Code Snippet 1.
<https://doi.org/10.18637/jss.v030.c01>
