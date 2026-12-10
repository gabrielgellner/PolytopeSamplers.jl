# PolytopeSamplers.jl

[![Docs](https://img.shields.io/badge/docs-dev-blue.svg)](https://gabrielgellner.github.io/PolytopeSamplers.jl/dev/)
[![CI](https://github.com/gabrielgellner/PolytopeSamplers.jl/actions/workflows/CI.yml/badge.svg)](https://github.com/gabrielgellner/PolytopeSamplers.jl/actions/workflows/CI.yml)

> **Note:** This package was developed with Claude Code, and much of its code was written
> with AI assistance. Users who are not comfortable with AI-generated code should take
> that into account before adopting it. The tests check every sampler against exact
> moments and against the test cases of volesti, hopsy, hops and PolyRound; see
> [How the samplers are tested](https://gabrielgellner.github.io/PolytopeSamplers.jl/dev/testing/).

Markov chain Monte Carlo sampling of the uniform distribution, or a density, on a convex
polytope `lower .<= x .<= upper`, `A * x .<= b`, `C * x .== d`, with effective sample
sizes, R̂ and Monte Carlo standard errors for every coordinate. Linear programs for the
warmup are solved with [HiGHS](https://highs.dev). The package was called HRMCMC.jl until
2026.

```julia
using Pkg
Pkg.add(url = "https://github.com/gabrielgellner/PolytopeSamplers.jl")
```

The package needs Julia 1.13.

## Usage

```julia
using PolytopeSamplers, Random

# The triangle x ≥ 0, x1 + x2 ≤ 1
P = Polytope([0.0, 0.0], [1.0, 1.0]; A = [1.0 1.0], b = [1.0])

r = sample_until_converged(Xoshiro(1), warmup(P); target_ess = 1_000)
r.diagnostics.mean, r.diagnostics.mcse_mean
X = reduce(hcat, r.chains)            # one point per column
```

`warmup` removes redundant constraints, finds the equalities and rounds the polytope.
`sample_until_converged` lengthens four chains until every coordinate has an effective
sample size of `target_ess` and R̂ below 1.01. `sample` implements the
[AbstractMCMC](https://github.com/TuringLang/AbstractMCMC.jl) interface for runs of fixed
length.

## Samplers

- `BilliardWalk()` (Chalkis et al. 2021), the default for the uniform distribution.
- `CoordinateHitAndRun()`, CHRR (Haraldsdóttir et al. 2017), the default for densities.
- `HitAndRun()` and `ACHR()`.
- `DikinWalk()` and `VaidyaWalk()`, Metropolis-filtered barrier walks that need no rounding.
- `CRHMC()`, constrained Riemannian Hamiltonian Monte Carlo (Kook et al. 2022).

[Choosing a sampler](https://gabrielgellner.github.io/PolytopeSamplers.jl/dev/samplers/)
compares them with benchmarks. `Target(P, ℓ)` samples the density proportional to
`exp(ℓ(x))` on a polytope.

## Linear inverse models from R

`LIM.read(path)` reads a model in the text format of the R package LIM, and `Polytope(m)`
gives the polytope that `limSolve::xsample` samples:

```julia
m = LIM.read("foodweb.txt")
r = sample_until_converged(Xoshiro(1), warmup(Polytope(m)))
```

[Coming from limSolve](https://gabrielgellner.github.io/PolytopeSamplers.jl/dev/limsolve/)
maps limSolve's functions to this package's.

## Documentation

The [manual](https://gabrielgellner.github.io/PolytopeSamplers.jl/dev/) covers polytopes
and warmup, sampling and convergence, the samplers, densities, parallel sampling, long runs
written to disk, volume, overlap of polytopes, and how the samplers are tested. Cite the
package with the version you used; `CITATION.cff` holds the metadata.

## Development

Tasks are run with [just](https://github.com/casey/just):

```sh
just setup      # install Runic and JETLS as Julia apps, instantiate environments
just ci         # formatting check, JETLS lint and tests
just docs       # build the documentation
just stress     # convergence stress tests (about 10 minutes)
```

## License

GPL-3.0-or-later, see `LICENSE.md`. Parts of the package adapt code from other open-source
samplers; each such file names its source and license.
