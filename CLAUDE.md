# PolytopeSamplers.jl

Uniform sampling of convex polytopes by MCMC (hit-and-run and artificial centering
hit-and-run so far), with warmup linear programs solved by HiGHS through JuMP. Called
HRMCMC.jl until 2026. The main
use is sampling the interaction strengths of food webs consistent with an equilibrium, as in
[constrained-foodwebs](https://github.com/gabrielgellner/constrained-foodwebs).

## Layout

- `src/polytope.jl`: `Polytope` (`lower .<= x .<= upper`, `A * x .<= b`, `C * x .== d`,
  with `A` and `C` both dense or both `SparseMatrixCSC`; `dense(P)` gives the copy that
  `warmup` and `retained_fraction` work on, `sparse_matrices(P)` the one of `sparse_warmup`),
  `isfeasible`, `isempty`, the JuMP model of a polytope, and `solve!`, which every linear
  program goes through: for HiGHS it solves again without presolve after INFEASIBLE_OR_UNBOUNDED
  and by a cold primal simplex after an optimum it does not certify feasible (#150).
- `src/lim.jl`: the `LIM` submodule, which reads linear inverse models in the text format
  of the R package LIM into `LIM.Model` (limSolve's `E x = F`, `G x ≥ H`, rows in
  `LIM::Setup`'s order, with each row's line in the file) for `Polytope(m)`, which can keep
  only some inequality rows (`inequalities = rows`). It follows LIM 1.4.7.2's reading rules, found by
  running `Setup` on test files; `test/fixtures/make_lim.R` regenerates the fixture that
  `test/lim.jl` compares with. Input that LIM rejects or misreads throws `LIM.FormatError`.
- `src/warmup.jl`: `warmup`, which rescales the variables by geometric-mean scaling
  (`scaled_polytope` and `gmscale` in `polytope.jl`, from PolytopeSamplerMatlab) and works in
  the scaled variables, converting widths to the original units before comparing them with
  `atol`. Its numerical safeguards (checked linear programs with retries, dependent
  equality rows, ellipsoid start-point clamps, final checks) each follow a reference
  sampler and cite it; check the references before adding one. By default removes
  redundant bounds and inequalities (one
  program each, `prune`), solves one Chebyshev-center program and one
  boundedness program (or, with `extremes = true`, the `2n` coordinate programs), finds the
  equalities that hold over the polytope (explicit, fixed coordinates, tight inequalities),
  and writes the polytope as `x = center + transform * z`, `G z ≤ h` with unit-norm rows.
  Samplers move in `z`. `WarmupCache` holds values computed on first use and shared by
  chains under a lock: `G Gᵀ` for the billiard walk and the extreme points for `ranges`
  and ACHR. `ranges` gives each coordinate's minimum and maximum (flux variability
  analysis).
- `src/sparse_warmup.jl`: `sparse_warmup` and `SparseWarmup`, for polytopes with many
  variables and sparse constraints: every variable bounded. One linear program (the
  Chebyshev center in the affine hull), more when inequalities hold with equality (found as
  in `warmup`; a row of one variable fixes it, a row of two substitutes one variable for the
  other (`Reduction`, `x = x0 + T y`), and fixed and substituted variables leave the problem), the
  analytic center by Newton
  steps, and the rounding `R = H^{-1/2}` by the Dikin ellipsoid there, computed block by
  block over the variables that share an inequality; `G = M R` and `E = C R` stay sparse.
- `src/sparse_billiard.jl`: the billiard walk on a `SparseWarmup`, in all `n` variables
  with directions projected onto `E y = 0` through the factor of the `p × p` matrix
  `E Eᵀ`; a reflection costs `O(m + n)`. Prototypes and measurements in `benchmark/sparse/`
  on the `sparse-billiard-prototype` branch.
- `src/sparse_crhmc.jl`: CRHMC on a `SparseWarmup`, running the integrator of `crhmc.jl`
  (which reaches the metric through `metric!`, `grad_potential!`, `hamiltonian`,
  `refresh_momentum!`, `midpoint_velocity!`, `project!` and `constraints`) with the
  block-diagonal barrier metric and a dense `p × p` factor of `E g⁻¹ Eᵀ`, as
  PolytopeSamplerMatlab does in the original variables. The prototype and its measurements
  are on the `sparse-crhmc-prototype` branch (#228).
- `src/rounding.jl`: the Chebyshev center, the maximum-volume inscribed ellipsoid (adapted
  from volesti and PolyRound), the ellipsoid rounding loop, and rounding from billiard-walk
  samples (the MMCS phases, adapted from volesti).
- `src/density.jl`: `Target` (a warmup with a log density, LogDensityProblems or a
  function), its evaluation in `z`, slice sampling on a chord, and `GaussianTarget` and
  `ExponentialTarget`, whose quadratic log densities hit-and-run draws exactly on a chord
  (truncated normal and exponential samplers of Robert 1995). `GaussianTarget` also takes
  unbounded polyhedra: its warmup comes from the polyhedron cut by a box around the
  Gaussian's mode, has `bounded = false`, and only hit-and-run samples it, on chords that
  may be infinite. States carry the density
  as a type parameter, `nothing` for the uniform distribution, so the uniform steps keep no
  density code and stay allocation free.
- `src/sampler.jl`: `PolytopeSampler`, `HitAndRun`, `ACHR`, `CoordinateHitAndRun` (slack
  updates adapted from hops), the allocation-free steps and the AbstractMCMC
  interface (`step`, `bundle_samples`, `sample` for a `Polytope`). `Warmup` and `Polytope`
  are `AbstractMCMC.AbstractModel`s.
- `src/billiard.jl`: `BilliardWalk`, the accelerated billiard walk (adapted from volesti).
- `src/crhmc.jl`: `CRHMC`, constrained Riemannian HMC in the reduced coordinates (dense
  metric `Gᵀ S⁻² G`), adapted from PolytopeSamplerMatlab; the implicit midpoint rule refines
  its solve with the start-of-step factor and refactors every 5 iterations, as rejections
  from failed integrations bias the chain (see the comments).
- `src/barrier.jl`: `DikinWalk` and `VaidyaWalk`, Metropolis-filtered barrier walks (adapted
  from polytopewalk, whose proposal draws with the wrong Cholesky factor; see the comment
  above `step!`).
- `src/streaming.jl`: `foreach_draw`, which runs the steps of `sample` and hands each kept
  point (the state's buffer) to a function, for one chain or one function per chain of an
  ensemble, and returns the final states; `foreach_state` passes the state instead. The
  stubs of `write_draws` and `read_draws`, whose methods are in
  `ext/PolytopeSamplersArrowExt.jl` (loaded with Arrow): chains append blocks of points to
  an Arrow IPC stream under a lock, and the file is closed in a `finally`.
- `src/adaptive.jl`: `sample_until_converged` (chains lengthened until ESS and R̂ targets, thinned to bound memory)
  and `mmcs`.
- `src/volume.jl`: `volume`, multiphase Monte Carlo with cooling balls or, from 100
  dimensions, cooling Gaussians (schedules adapted from volesti), each ratio from coordinate
  hit-and-run chains on polytope ∩ ball or on a truncated Gaussian run to a Monte Carlo
  standard error, giving a standard error of the log volume.
- `src/overlap.jl`: `intersect` of two polytopes and `retained_fraction`, the share of the
  volume that each step of added constraints keeps: exact for redundant, empty and
  lower-dimensional steps (linear programs), otherwise multiphase Monte Carlo that lowers
  each added inequality through thresholds, re-warming each body, with the ratio routine of
  `volume.jl`.
- `src/projection.jl`: `projection`, the exact polygon of `A * x` for two rows `A`: axis
  extremes first, then one linear program along each edge's outward normal, inserting the
  optimum as a vertex while it lies beyond the edge.
- `src/diagnostics.jl`: `diagnostics`, ESS, R̂, means, standard deviations and their Monte
  Carlo standard errors per coordinate via MCMCDiagnosticTools.
- `src/tables.jl`: `drawtable` and `summarytable`, chains and diagnostics as named tuples of
  vectors, which Tables.jl sinks take without a dependency on Tables.jl.
- `src/progress.jl`: progress of streamed runs (`progress` keyword): chains store their kept
  points in atomics after every block of 100, and the chain that finds the interval elapsed
  logs one `@info` for all (compare-and-swap on the last report time), with steps per second
  and the time left from the slowest chain.
- `src/online.jl`: `OnlineSummary` (Welford means and variances, batch sums whose batch size
  doubles to keep 64 to 128 batches), `diagnostics` of summaries (pooled lugsail batch-means MCSE,
  Gelman–Rubin R̂), `DrawHistogram` (fixed bins of one or two linear functions), and
  `summarize_until_converged` (rounds of doubling length after a burn-in, each the second
  half of the chains, its halves giving split R̂).
- `src/archive.jl`: `constraint_hash` (SHA-256 of a polytope's constraints), the metadata
  of archives, `split_chains` (a wide table back into chains, shared with `read_draws`),
  and the stubs of `write_archive` and `read_archive`, whose methods are in
  `ext/PolytopeSamplersParquet2Ext.jl` (loaded with Parquet2): one row group per chain.
- `src/checkpoint.jl`: `save_checkpoint` and `load_checkpoint` (the arrays and counters of a
  chain state with its RNG, restored into a new state of the model), `save_warmup` and
  `load_warmup` (Base types only; the cache's lock and optimizer are rebuilt), written
  atomically through a temporary file and a rename. `foreach_state` takes `checkpoint` and
  `resume` directories, one `chain$j.jls` file per chain.
- `ext/PolytopeSamplersMCMCChainsExt.jl`: `bundle_samples` for `chain_type =
  MCMCChains.Chains`, loaded with MCMCChains, with each step's `getstats` in `internals`.
  A new sampler state implements `getparams` and `getstats`.
- `test/correctness.jl`: checks adapted from the test suites of volesti, hopsy, hops and
  PolyRound (cube, skinny cube, simplex, vertex starts, Chebyshev centers). Add the checks
  of a reference implementation here when porting a new method.
- `test/`: one test file per source file. Workspace project with the test-only dependencies.
- `docs/`: the Documenter.jl manual, a workspace project (`just docs`). Pages in
  `docs/src/` run their `@example` blocks at build time, so a stale example fails the
  build; `checkdocs = :exports` fails it when an exported name is missing from the API
  reference, one page per section in `docs/src/api/` (Documenter warns at 100 KiB per
  page and fails at 200 KiB). Update the benchmark tables in `samplers.md` with `just bench` when a sampler's
  performance changes.
- `examples/`: worked problems, as a separate project with this package by path and
  standard libraries only. `foodweb_study.jl` builds the webs, biomasses, growth rates and
  polytope of the original study (adapted from FoodWebs.jl v0.9.2, kept free of it so that
  a release never waits on a FoodWebs release), `constrained_foodweb.jl` compares the
  samplers on one web, `foodweb_replicates.jl` runs many webs in parallel threads. The
  docs page `foodwebs.md` includes `foodweb_study.jl` and runs it at build time.
- `benchmark/speed.jl`: the speed tables of `docs/src/samplers.md` (`just bench`), as a separate
  project like `examples/`. Every timed run uses one Julia and one BLAS thread, lasts at
  least 5 s and is repeated 3 times; run it on a quiet machine, as background load changed
  the timings of identical chains by a factor of 2.
- `benchmark/scaling.jl`: the Large food webs tables of `docs/src/samplers.md`
  (`just bench-scaling`), time and peak memory of each phase of `warmup`, the samplers,
  `ranges` and `volume` on food webs of 15 to 200 species, each in a child process stopped
  at a time and memory limit. `warmup` takes `timings` through `warmup_slice` and
  `round_slice!` for it.
- The 2018–2019 history of the original prototype is kept in git; the package was rewritten
  in 2026 for Julia 1.13.

## Conventions

- Samples are the columns of the returned matrix; several chains are a vector of matrices.
- Compare samplers by effective samples per second from `diagnostics` over several chains.
- Functions that draw random numbers take an optional leading `rng::AbstractRNG`.
- The step clamps constraint slacks at zero and ignores direction components below
  `ZERO_TOL`, so rounding never gives an interval that excludes the current point; it does
  not tighten bounds.
- `step!` is type stable and allocation free; `test/sampler.jl` (uniform states) and
  `test/density.jl` (function and Gaussian targets) enforce this with JET's `@test_opt` and
  AllocCheck. Keep it so when adding a method.
- Julia 1.13 only. Imports are explicit (`using X: a, b`), checked by ExplicitImports.

## Adapting code from other samplers

The package is GPL-3.0-or-later so that it can adapt code from volesti and dingo (LGPL-3),
the COBRA Toolbox and PolytopeSamplerMatlab (GPL-3), COBREXA.jl (Apache-2.0), cobrapy
(GPL-2+/LGPL-2+) and hopsy, PolyRound and polytopewalk (MIT). Port from the paper and read
the reference code for the details that make it robust (tolerances, degenerate cases,
step-size rules). When a function adapts code, say so in a comment above it, naming the
project, file, commit and license, and keep the original copyright line.

## Tests

Test sampling against exact moments of the uniform distribution (unit square, simplex) or
a large rejection sample (the pentagon of the original test), under several seeds, with
tolerances of about five standard errors. Prefer the Monte Carlo standard errors from
`diagnostics` over fixed tolerances: they test the error bars users report too. Every new
sampler joins `ALL_METHODS` in `test/helpers.jl`, which `test/sampler.jl`,
`test/correctness.jl` and `test/stress.jl` run. Each test file runs in a module of its
own with the helpers of `test/helpers.jl`.

`test/stress.jl` (`just stress`, about 10 minutes, not part of `just ci`) checks that R̂
flags chains started near corners, that runs lengthened until R̂ < 1.01 give correct moments
on hard geometry, and that mixing cost grows with dimension as published (CHRR moves per
effective sample as n²). Run it after changing a sampler, rounding or diagnostics. Check a new stochastic test under 50 or more
shifted seeds before trusting it.

## Commands

```sh
just setup      # install Runic and JETLS as Julia apps, instantiate environments
just fmt        # format with Runic
just ci         # formatting check, JETLS lint and tests; run before every push and merge
just ci-fresh   # the tests with every environment resolved from scratch, before a release
just stress     # convergence stress tests (about 10 minutes)
just bench      # speed tables of samplers.md (about an hour, on a quiet machine)
just bench-scaling  # Large food webs tables of samplers.md (a few hours)
just docs       # build the documentation
just example constrained_foodweb
```

## Checks

GitHub Actions runs `.github/workflows/CI.yml` (tests, Runic, JETLS) on pull requests, `main`
and release tags, and `Docs.yml` builds the manual on pull requests and deploys it to the
`gh-pages` branch from `main` and release tags. Pull requests test on Linux only, as macOS
runners queue for many minutes; `main` and release tags also test on macOS. The repository
is public, so the runners are free. Run `just ci` before pushing, and merge when the pull
request's checks are green. After merging, check the macOS run on `main` and fix a failure
before the next release. Before a release, or after changing a dependency or a compat
entry, run `just ci-fresh`, which resolves every environment from scratch.

## Commits

Conventional commits, `type(scope): subject`, with the issue as `(#N)` at the end when
there is one. git-cliff builds `CHANGELOG.md` from the subjects (`cliff.toml`): the type
picks the section an entry lands in, and git-cliff drops a subject it cannot parse.

- `feat` → Features, `fix` → Bug Fixes, `docs` → Documentation, `perf` → Performance,
  `refactor` → Refactoring, `test` → Testing, `chore` → Miscellaneous.
- `!` after the type or scope (`fix!:`, `feat(sampler)!:`) marks a breaking change: it heads
  the entry under Breaking Changes and bumps the minor version while we are pre-1.0.
- `ci`, `chore(release)` and merge commits are left out of the changelog.
- Write the subject as the changelog line a user reads: what changed, in the imperative
  ("Add the nested-hierarchy model").

Releases run through `just release-1-preview` … `just release-4-merge`: preview the
version, write the changelog on a `release/vX` branch (edit it by hand if needed), open the
release PR with the version bumped in `Project.toml`, then merge, tag the merge commit and
create the GitHub release from the edited changelog section.

## Writing style

These rules cover all prose written for this repo: comments, docstrings, documentation,
commit messages, issues and PRs.

Write in plain language. State claims directly, in the order the reader
needs them. Use subject-verb-object sentences, concrete nouns, and the
actual number, name, or mechanism instead of an allusion to it.

Follow these rules from Strunk & White:

- Put statements in positive form.
- Use definite, specific, concrete language.
- Omit needless words.

Avoid these constructions everywhere (sentences, headings, titles, lists):

- Contrast by negation: "not X, but Y", "it's not about X, it's about Y",
  "X isn't the problem; Y is". State Y. Mention X only if someone
  actually holds that view.
- Hook clauses that read like half a question: "what X doesn't tell you",
  "the part nobody mentions", "the evidence Y lacks", "why this matters".
  State the fact the clause points at.
- Colon reveals: "The real issue: ...", "Here's the thing: ...",
  "The short version: ...". Drop the setup and write the sentence.
- Punchline structure: ending a sentence or list on a twist, a dramatic
  final item, or a short fragment for emphasis.
- Rhetorical questions that the text then answers.
- Framing work or ideas by what is missing when you can name what is
  present or proposed.

Titles (milestones, issues, PRs, headings):

- Name the deliverable or scope as a plain noun phrase or imperative.
  A reader should know from the title alone what gets merged or decided.
- Use a colon only to separate a component name from the work item
  (e.g. "Query DSL: add DuckDB backend"), never to introduce a hook.

Examples:

```text
Bad:  Conformance evidence: what the green checks do not prove
Good: Conformance: add negative and edge-case test fixtures

Bad:  Query DSL: a second backend, and the evidence the first one lacks
Good: Query DSL: add second backend; add validation tests for SQL backend

Bad:  The green checks tell you less than you'd think.
Good: The green checks only cover valid inputs; there are no tests
      for malformed DSDs or constraint violations.

Bad:  The problem isn't performance — it's correctness.
Good: The cache returns stale codelists after a version bump.

Bad:  Here's what the benchmark doesn't show: cold-start latency.
Good: The benchmark measures warm queries only; cold-start latency
      is untested.
```

Before finishing, reread the output. Rewrite any sentence that delays its
point, contrasts with a claim nobody made, or alludes to a fact instead of
stating it.
