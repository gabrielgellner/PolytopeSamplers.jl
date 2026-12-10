# API reference

```@meta
CurrentModule = PolytopeSamplers
```

## Polytopes and warmup

```@docs
Polytope
isfeasible
Base.isempty(::Polytope)
Base.intersect(::Polytope, ::Polytope)
warmup
Warmup
dimension
ranges
projection
least_distance
```

## Linear inverse models

```@docs
LIM
LIM.read
LIM.Model
LIM.FormatError
LIM.variable
LIM.variable_ranges
LIM.variable_matrix
LIM.nflows
Polytope(::LIM.Model)
```

## Targets

```@docs
Target
GaussianTarget
ExponentialTarget
LeastSquaresTarget
```

## Sampling

```@docs
sample(::AbstractRNG, ::Polytope, ::PolytopeSampler, ::Integer)
foreach_draw
OnlineSummary
DrawHistogram
diagnostics(::AbstractVector{OnlineSummary})
summarize_until_converged
write_draws
read_draws
sample_until_converged
mmcs
diagnostics
drawtable
summarytable
write_archive
read_archive
PolytopeSamplers.constraint_hash
save_checkpoint
load_checkpoint
save_warmup
load_warmup
volume
retained_fraction
```

## Samplers

```@docs
BilliardWalk
CoordinateHitAndRun
HitAndRun
CRHMC
DikinWalk
VaidyaWalk
ACHR
PolytopeSampler
AbstractHitAndRun
```

`MCMCThreads`, `MCMCSerial` and `MCMCDistributed` are re-exported from AbstractMCMC.
