"""
    volume([rng], P::Polytope; error = 0.1, nchains = 4, n = 500, max_n = 1_000_000, cooling = :auto, kwargs...)
    volume([rng], w::Warmup; error = 0.1, nchains = 4, n = 500, max_n = 1_000_000, cooling = :auto)

Estimate the volume of a polytope by multiphase Monte Carlo, with cooling balls (Chalkis,
Emiris & Fisikopoulos 2023, `cooling = :balls`) or cooling Gaussians (Cousins & Vempala
2016, `cooling = :gaussians`). The default `:auto` takes balls below 100 dimensions and
Gaussians from 100 up: balls need about `k` phases in dimension `k` and Gaussians about
`√k`, and on the 264-dimensional polytope of a 30-species food web Gaussians took 40 phases
and 30 s, balls 61 phases and 70 s. Given a [`Polytope`](@ref), the other keyword arguments
go to [`warmup`](@ref). For a polytope with equalities, this is the `k`-dimensional volume
of the slice it lies on, in the units of its variables; a single point has volume 1.

Both work in the coordinates `z` of the warmup, centered at `z = 0`, and write the volume of
the polytope `K` as a product of ratios, each estimated from `nchains` coordinate
hit-and-run chains.

- Cooling balls cut `K` by balls `B(ρ₁) ⊃ B(ρ₂) ⊃ …`, chosen so that each body
  `K ∩ B(ρᵢ₊₁)` holds about an eighth of the volume of `K ∩ B(ρᵢ)`, down to a last ball of
  which 10–15% lies in `K`. The volume is the product of the volume of the last ball, the
  share of it inside `K`, estimated from independent uniform points of the ball, and the
  ratios `vol(K ∩ B(ρᵢ)) / vol(K ∩ B(ρᵢ₊₁))`, each the share of the chains' states on
  `K ∩ B(ρᵢ)` inside the next ball.
- Cooling Gaussians restrict `exp(-aᵢ |z|²)` to `K` for `a₀ > a₁ > … > 0`, with 40–60% of
  the first Gaussian inside `K` and each next coefficient as small as keeps the relative
  variance of the ratio of the two Gaussians below 0.5 at the chains' points. The volume is
  the integral of the first Gaussian, `(π / a₀)^(k/2)` times the share of its independent
  points inside `K`, times the means of `exp((aᵢ - aᵢ₊₁) |z|²)` under each Gaussian, the
  last taking `aᵢ₊₁ = 0`, the uniform distribution on `K`.

The chains of each phase continue from those that chose its ball or Gaussian. They first
run `2n` sweeps and keep the last `n`, then lengthen, keeping the second half, until R̂ of
the distance from the center is below 1.01 and the Monte Carlo standard error of the ratio
is small enough for `error`; each round extrapolates the length from the last one's
standard error, at most doubling it. The variance `error²` of the log volume is split as in
volesti: `error² / 4L` for the share from independent points, which are cheap, and the rest
equally over the `L - 1` ratios from chains.

Returns a named tuple:

- `volume` and `log_volume`;
- `log_stderr`: the standard error of `log_volume`, about the relative standard error of
  `volume`, from the Monte Carlo standard errors of the phases, which are independent; at
  most `error` when every phase converges;
- `cooling`: `:balls` or `:gaussians`;
- `schedule`: the radii of the balls, from `Inf` (the polytope itself) to the last ball, or
  the coefficients `aᵢ` of the Gaussians, ending with 0;
- `ratios`: for balls, the estimated share of each body inside the next ball, then the share
  of the last ball inside the polytope; for Gaussians, the share of the first Gaussian inside
  the polytope, then the ratio of the integral of each Gaussian to the last;
- `converged`: whether every phase reached its error before keeping `max_n` sweeps per chain
  (of `2max_n` run);
- `warmup`.

This adapts the annealing schedules of volesti's `volume_cooling_balls` and
`volume_cooling_gaussians`, and differs in its stopping rule: volesti stops each phase when a
sliding window of running ratios varies little, which gives no standard error; here each
phase runs until its Monte Carlo standard error, which accounts for the correlation of the
chain, meets the target.

Chalkis, A., Emiris, I. Z. & Fisikopoulos, V. (2023). A practical algorithm for volume
estimation based on billiard trajectories and simulated annealing. ACM Journal of
Experimental Algorithmics 28. <https://doi.org/10.1145/3584182>

Cousins, B. & Vempala, S. (2016). A practical volume algorithm. Mathematical Programming
Computation 8, 133–160. <https://doi.org/10.1007/s12532-015-0097-z>

# Examples
```julia
cube = Polytope(zeros(10), ones(10))
v = volume(Xoshiro(1), cube)
v.volume, v.log_stderr  # about 1
```
"""
function volume(
        rng::AbstractRNG, w::Warmup; error::Real = 0.1, nchains::Integer = 4, n::Integer = 500,
        max_n::Integer = 1_000_000, cooling::Symbol = :auto,
    )
    check_run_args(; error, nchains, n, max_n)
    cooling in (:auto, :gaussians, :balls) ||
        throw(ArgumentError("cooling must be :auto, :gaussians or :balls, got :$cooling"))
    check_bounded(w, "volume")
    k = dimension(w)
    cooling === :auto && (cooling = k < GAUSSIAN_DIMENSION ? :balls : :gaussians)
    k == 0 && return (;
        volume = 1.0, log_volume = 0.0, log_stderr = 0.0, cooling, schedule = Float64[],
        ratios = Float64[], converged = true, warmup = w,
    )
    r_in = minimum(w.h) # the largest ball centered at z = 0 inside the polytope
    r_in > 0 || throw(ArgumentError("the warmup center is not inside the polytope"))
    cool = cooling === :balls ? cooling_balls : cooling_gaussians
    log_volume, variance, schedule, ratios, converged = cool(rng, w, r_in; error, nchains, n, max_n)
    log_volume += 0.5 * logdet(Symmetric(w.transform' * w.transform))
    log_stderr = sqrt(variance)
    converged || @warn "volume: some phases did not reach their error after $max_n points per chain" log_stderr
    return (;
        volume = exp(log_volume), log_volume, log_stderr, cooling, schedule, ratios, converged,
        warmup = w,
    )
end

function volume(
        rng::AbstractRNG, P::Polytope; error::Real = 0.1, nchains::Integer = 4, n::Integer = 500,
        max_n::Integer = 1_000_000, cooling::Symbol = :auto, kwargs...,
    )
    return volume(rng, warmup(rng, P; kwargs...); error, nchains, n, max_n, cooling)
end

volume(model::Union{Warmup, Polytope}; kwargs...) = volume(default_rng(), model; kwargs...)

# Adapted from volesti, include/volume/volume_cooling_balls.hpp (commit 064e18c, LGPL-3.0;
# Copyright (c) 2012-2020 Vissarion Fisikopoulos, 2018-2020 Apostolos Chalkis): of the
# variance error² of the log volume, the share from cheap independent points gets error²/4L
# and the L - 1 chain phases split the rest. Returns the targets of the two.
function error_split(error, L)
    return error / (2 * sqrt(L)), error * sqrt((4L - 1) / (4L * (L - 1)))
end

# The log volume in `z` by cooling balls, its variance, the radii, the ratios and whether
# every phase converged
function cooling_balls(rng, w::Warmup, r_in; error, nchains, n, max_n)
    k = dimension(w)
    ρ_last = last_ball_radius(rng, w, r_in)
    radii, pilots = ball_schedule(rng, w, r_in, ρ_last, nchains)
    L = length(radii)
    share_target, target = error_split(error, L)
    log_volume = log_ball_volume(k, ρ_last)
    variance = 0.0
    ratios = Float64[]
    converged = true
    for i in 1:(L - 1)
        r, se, ok = body_ratio(pilots[i], radii[i + 1]^2; target, n, max_n)
        r > 0 || throw(ErrorException("volume: no point of phase $i fell in the next ball after $max_n points per chain; raise max_n"))
        push!(ratios, r)
        log_volume -= log(r)
        variance += (se / r)^2
        converged &= ok
    end
    f, se = polytope_share(rng, w, (rng, z) -> ball_point!(rng, z, ρ_last), share_target)
    push!(ratios, f)
    log_volume += log(f)
    variance += (se / f)^2
    return log_volume, variance, radii, ratios, converged
end

# The log volume in `z` by cooling Gaussians, its variance, the coefficients `aᵢ` of the
# Gaussians `exp(-aᵢ |z|²)` followed by 0 (the uniform distribution), the ratios and whether
# every phase converged
#
# Adapted from volesti, include/volume/volume_cooling_gaussians.hpp (commit 0f03057, LGPL-3.0;
# Copyright (c) 2012-2020 Vissarion Fisikopoulos, 2018-2020 Apostolos Chalkis), after Cousins
# & Vempala (2016): Gaussians centered at the center of the warmup, a bound on the relative
# variance of each ratio (GAUSSIAN_VARIANCE), and coordinate hit-and-run on the truncated Gaussian
# (volesti's default walk). It differs in three places, so that every factor of the volume
# has a standard error: the mass of the first Gaussian inside the polytope comes from
# independent Gaussian points (volesti takes all of it, within 10% of `error` by a tail
# bound), the last phase reaches the uniform distribution (volesti stops when a ratio is
# below 1.001 and takes it as 1), and each ratio runs to its Monte Carlo standard error
# (volesti stops when a window of running means varies little).
function cooling_gaussians(rng, w::Warmup, r_in; error, nchains, n, max_n)
    k = dimension(w)
    a0 = first_gaussian(rng, w, r_in)
    coefficients, pilots = gaussian_schedule(rng, w, a0, r_in, nchains)
    push!(coefficients, 0.0)
    phases = length(pilots)
    share_target, target = error_split(error, phases + 1)
    f, se = polytope_share(rng, w, gaussian_point(a0), share_target)
    # ∫_K exp(-a₀ |z|²) dz is the share f of the Gaussian's integral (π / a₀)^(k/2)
    log_volume = k / 2 * log(π / a0) + log(f)
    variance = (se / f)^2
    ratios = [f]
    converged = true
    for i in 1:phases
        a, next = coefficients[i], coefficients[i + 1]
        # the mean of exp((a - next)(|z|² - shift)) under the Gaussian of `a`
        r, se, ok = body_ratio(pilots[i], next; target, n, max_n)
        logr = log(r) + (a - next) * pilots[i][1].tracker.shift
        push!(ratios, exp(logr))
        log_volume += logr
        variance += (se / r)^2
        converged &= ok
    end
    return log_volume, variance, coefficients, ratios, converged
end

# The dimension from which `cooling = :auto` uses Gaussians: on cubes and simplices of 60,
# 100, 150 and 200 dimensions, cooling Gaussians took 1.5 to 2.1 times as long as cooling balls
# at 60, 0.8 to 1.3 times at 100 and 0.4 to 0.9 times at 150 and 200, and 0.4 times on the
# food web of 30 species (264 dimensions, 40 phases against 61)
const GAUSSIAN_DIMENSION = 100

# The bound on the relative variance `var(Y) / mean(Y)²` of the ratio `Y` of the next
# Gaussian to this one, estimated from the pilot points of this one. volesti's bound of 2
# biased the log volume low by 0.6 to 0.7 standard errors on the 20- and 60-dimensional
# simplices over 50 seeds, 1 by 0.4 and 0.1, and 0.5 by 0.1 and 0.02: the pilot rarely sees
# the large `|z|²` that dominate `E[Y²]`, so it underestimates the variance of a long step.
const GAUSSIAN_VARIANCE = 0.5
# The share of the first Gaussian that lies in the polytope
const GAUSSIAN_SHARE_LOW = 0.4
const GAUSSIAN_SHARE_HIGH = 0.6

# A point of the Gaussian exp(-a |z|²), whose coordinates have standard deviation 1/√(2a)
gaussian_point(a) = (rng, z) -> (randn!(rng, z); z .*= 1 / sqrt(2a))

# The coefficient `a₀` of the first Gaussian, of which a share between GAUSSIAN_SHARE_LOW and
# GAUSSIAN_SHARE_HIGH lies in the polytope, by bisection in `log a` on the share of
# BALL_PILOT points. The share rises with `a`; the search starts where `|z|` is about `r_in`.
# volesti takes the `a₀` at which a tail bound puts 10% of `error` of the mass outside, a
# Gaussian that the rounded polytope holds almost whole and that needs more phases.
function first_gaussian(rng, w, r_in)
    lo, hi = 0.0, Inf
    a = dimension(w) / (2 * r_in^2)
    for _ in 1:200
        f = polytope_hits(rng, w, gaussian_point(a), BALL_PILOT) / BALL_PILOT
        if f < GAUSSIAN_SHARE_LOW
            lo = a
        elseif f > GAUSSIAN_SHARE_HIGH
            hi = a
        else
            return a
        end
        a = isinf(hi) ? 2a : lo == 0 ? hi / 2 : sqrt(lo * hi)
    end
    # As for the last ball, `polytope_share` estimates any share above zero
    @warn "volume: the search for the first Gaussian ended with a share outside [$GAUSSIAN_SHARE_LOW, $GAUSSIAN_SHARE_HIGH]; the estimate is valid but may take longer" maxlog = 1
    return a
end

# The coefficients `a₀ > a₁ > … > 0` of the Gaussians and the pilot chains on each, which
# `body_ratio` continues: from BALL_PILOT points of `|z|²` under each Gaussian, the next
# coefficient is the smallest whose ratio `exp((aᵢ - aᵢ₊₁) |z|²)` has relative variance at
# most GAUSSIAN_VARIANCE over those points, and the schedule ends when the uniform
# distribution (`a = 0`) meets that bound. volesti doubles the step `k` of `aᵢ (1 - 1/d)^k`
# instead (`get_next_gaussian`). Each Gaussian's chains continue from the last one's points.
function gaussian_schedule(rng, w::Warmup, a0, r_in, nchains)
    coefficients = [a0]
    pilots = Vector{CoordinateChain{GaussianTracker}}[]
    chains = [GaussianChain(Xoshiro(rand(rng, UInt64)), w, a0, r_in) for _ in 1:nchains]
    for _ in 1:1000
        a = last(coefficients)
        s = pilot!(chains) .^ 2
        # The ratio is evaluated as exp((a - next)(|z|² - shift)), which keeps it near 1
        shift = mean(s)
        for c in chains
            c.tracker.shift = shift
        end
        push!(pilots, chains)
        next = next_gaussian(a, s)
        next == 0 && return coefficients, pilots
        push!(coefficients, next)
        chains = [continued(c, next) for c in chains]
    end
    throw(ErrorException("volume: no Gaussian schedule after 1000 phases"))
end

# The relative variance of exp(Δ s) over the values `s`
function relative_variance(Δ, s)
    top = maximum(s)
    y = exp.(Δ .* (s .- top))
    return (std(y) / mean(y))^2
end

# The smallest coefficient below `a` whose ratio to the Gaussian of `a` has relative variance
# at most GAUSSIAN_VARIANCE over the values `s` of `|z|²`, or 0 when the uniform distribution
# does; the relative variance rises with `a - next`
function next_gaussian(a, s)
    relative_variance(a, s) <= GAUSSIAN_VARIANCE && return 0.0
    lo, hi = 0.0, a
    for _ in 1:60
        mid = (lo + hi) / 2
        if relative_variance(a - mid, s) <= GAUSSIAN_VARIANCE
            hi = mid
        else
            lo = mid
        end
    end
    return hi
end

# The share of each body that the next ball keeps, as volesti's bounds of 0.1 and 0.15
const BALL_SHARE_LOW = 0.1
const BALL_SHARE_HIGH = 0.15
const BALL_PILOT = 1200
# Uniform points of a ball tested at a time, by one product with `G`
const BALL_BATCH = 256

# log of the volume of the k-dimensional ball of radius ρ, π^(k/2) ρ^k / Γ(k/2 + 1)
function log_ball_volume(k, ρ)
    # Γ(k/2 + 1) is (k/2)! for even k and (k/2)(k/2 - 1)⋯(1/2)√π for odd k
    log_gamma = iseven(k) ? sum(log, 1:(k ÷ 2); init = 0.0) :
        sum(j -> log(j - 0.5), 1:((k + 1) ÷ 2)) + log(π) / 2
    return k / 2 * log(π) + k * log(ρ) - log_gamma
end

# A uniform point of the ball of radius ρ centered at 0, in `z`
function ball_point!(rng, z, ρ)
    randn!(rng, z)
    z .*= ρ * rand(rng)^(1 / length(z)) / norm(z)
    return z
end

# The number of `points` independent points from `point!(rng, z)` that lie in the polytope,
# tested BALL_BATCH at a time with one product G Z, which reads G by columns
function polytope_hits(rng, w, point!, points)
    Z = Matrix{Float64}(undef, size(w.G, 2), BALL_BATCH)
    Y = Matrix{Float64}(undef, size(w.G, 1), BALL_BATCH)
    hits = 0
    for first in 1:BALL_BATCH:points
        b = min(BALL_BATCH, points - first + 1)
        foreach(z -> point!(rng, z), eachcol(view(Z, :, 1:b)))
        mul!(view(Y, :, 1:b), w.G, view(Z, :, 1:b))
        hits += count(j -> all(i -> Y[i, j] <= w.h[i], axes(Y, 1)), 1:b)
    end
    return hits
end

# The share of `points` uniform points of the ball of radius ρ that lie in the polytope
ball_share_sample(rng, w, ρ, points) = polytope_hits(rng, w, (rng, z) -> ball_point!(rng, z, ρ), points) / points

# Adapted from volesti, include/volume/volume_cooling_balls.hpp (commit 064e18c, LGPL-3.0;
# Copyright (c) 2012-2020 Vissarion Fisikopoulos, 2018-2020 Apostolos Chalkis): the share
# bounds of 0.1 and 0.15, the first try at 2√k times the inner radius, and the bisection.
# The radius of the last ball, of which a share between BALL_SHARE_LOW and BALL_SHARE_HIGH
# lies in the polytope, by bisection on the share of BALL_PILOT uniform points (volesti's
# `get_first_ball`). The share falls from 1 at `r_in` to 0 once the ball holds the polytope.
function last_ball_radius(rng, w, r_in)
    k = size(w.G, 2)
    lo, hi = r_in, 2 * sqrt(k) * r_in
    for _ in 1:100
        f = ball_share_sample(rng, w, hi, BALL_PILOT)
        f < BALL_SHARE_LOW && break
        BALL_SHARE_LOW <= f <= BALL_SHARE_HIGH && return hi
        lo, hi = hi, 2hi
    end
    mid = (lo + hi) / 2
    for _ in 1:100
        mid = (lo + hi) / 2
        f = ball_share_sample(rng, w, mid, BALL_PILOT)
        if f < BALL_SHARE_LOW
            hi = mid
        elseif f > BALL_SHARE_HIGH
            lo = mid
        else
            return mid
        end
    end
    # volesti reports failure here (volume_cooling_balls.hpp:213). The radius is still
    # usable, as `polytope_share` estimates any share above zero, but a share far below
    # BALL_SHARE_LOW costs more points and one far above it more phases (#166).
    @warn "volume: the search for the last ball ended with a share outside [$BALL_SHARE_LOW, $BALL_SHARE_HIGH]; the estimate is valid but may take longer" maxlog = 1
    return mid
end

# The share of the points of `point!(rng, z)` that lie in the polytope, from independent
# points, with relative standard error at most `target`, and its standard error
function polytope_share(rng, w, point!, target)
    hits, total, batch = 0, 0, BALL_PILOT
    while true
        hits += polytope_hits(rng, w, point!, batch)
        total += batch
        f = hits / total
        se = sqrt(f * (1 - f) / total)
        f > 0 && se <= target * f && return f, se
        # the binomial sample size for the target, or twice as many points without hits
        batch = f > 0 ? max(ceil(Int, (1 - f) / (f * target^2)) - total, BALL_PILOT) : total
    end
    return
end

# Adapted from volesti, include/volume/volume_cooling_balls.hpp (commit 064e18c, LGPL-3.0;
# Copyright (c) 2012-2020 Vissarion Fisikopoulos, 2018-2020 Apostolos Chalkis): the sequence
# of balls and its stopping rule.
# The radii of the balls, from Inf to `ρ_last`: from BALL_PILOT points of each body
# `K ∩ B(ρᵢ)`, the next radius keeps a share of 1/8 of them, unless at least BALL_SHARE_LOW of
# them already lie in the last ball (volesti's `get_sequence_of_polytopeballs`, with the
# radius from a quantile of the distances in place of its bisection). Also returns the
# pilot chains of each body `K ∩ B(ρᵢ)` before the last ball, which `body_ratio` continues,
# as volesti carries its walk's state from one phase to the next.
function ball_schedule(rng, w::Warmup, r_in, ρ_last, nchains)
    radii = [Inf]
    pilots = Vector{CoordinateChain{BallTracker}}[]
    for _ in 1:1000
        chains, d = pilot_chains(rng, nchains, r -> BallChain(r, w, last(radii), r_in))
        push!(pilots, chains)
        if mean(<=(ρ_last), d) >= BALL_SHARE_LOW
            push!(radii, ρ_last)
            return radii, pilots
        end
        ρ = max(quantile(d, 1 / 8), ρ_last)
        push!(radii, ρ)
        ρ == ρ_last && return radii, pilots
    end
    throw(ErrorException("volume: no ball schedule after 1000 phases"))
end

# `nchains` chains from `make(rng)`, each with its own generator seeded from `rng`, and the
# values of `monitor` at BALL_PILOT of their points, after a burn-in of 100 sweeps
#
# Every chain starts in the ball of radius `r_in` around the center, so the starts are not
# spread over the body as R̂ assumes; the burn-in and the requirement R̂ < 1.01 on `monitor`
# compensate, and the log-volume z-scores of `test/stress.jl` have root mean square near 1.
# volesti runs a single chain and checks nothing (#166).
function pilot_chains(rng, nchains, make)
    chains = [make(Xoshiro(rand(rng, UInt64))) for _ in 1:nchains]
    return chains, pilot!(chains)
end

# Run `chains` for a burn-in of 100 sweeps, then BALL_PILOT points in all, returning the values
# of `monitor` at those points
function pilot!(chains)
    nchains = length(chains)
    per_chain = cld(BALL_PILOT, nchains)
    v = zeros(per_chain, nchains)
    Threads.@threads for j in 1:nchains
        c = chains[j]
        for _ in 1:100
            sweep!(c)
        end
        for i in 1:per_chain
            sweep!(c)
            v[i, j] = monitor(c)
        end
    end
    return vec(v)
end

# The share of the body of `chains` inside the next body, given by `next` (`ρ_next²` for
# chains on `K ∩ B(ρ)`, or the threshold of a halfspace for `CutChain`s), from the chains
# lengthened until R̂ of `monitor` (the distance from the center, or the cut's linear form)
# is below 1.01 and the relative Monte Carlo standard error of the share is at most
# `target`; returns the share, its standard error and whether it converged
function body_ratio(chains, next; target, n, max_n)
    nchains = length(chains)
    d = [Float64[] for _ in 1:nchains]
    f = [Float64[] for _ in 1:nchains]
    kept = n
    while true
        # `let`, so that the threaded closure captures a constant instead of the boxed `kept`
        let kept = kept
            Threads.@threads for j in 1:nchains
                c = chains[j]
                for _ in (length(d[j]) + 1):(2kept)
                    inside = sweep!(c, next)
                    push!(d[j], monitor(c))
                    push!(f[j], inside / length(c.z))
                end
            end
        end
        x = Array{Float64}(undef, kept, nchains, 1)
        inner = Array{Float64}(undef, kept, nchains, 1)
        for j in 1:nchains
            x[:, j, 1] = view(d[j], (kept + 1):(2kept))
            inner[:, j, 1] = view(f[j], (kept + 1):(2kept))
        end
        r = mean(inner)
        diag = ess_rhat(x; NO_MAXLAG...)
        rhat = only(diag.rhat)
        # When every point lies inside the next body, the share it misses is below 3 / ESS
        # with 95% confidence (the rule of three), taking the ESS of `monitor`; half of that
        # is the standard error, so that two standard errors span the bound. It was 0, which
        # claimed an exact ratio for a cut too thin for the chains to reach (#155).
        se = if r == 1
            ess = only(diag.ess)
            isfinite(ess) && ess > 0 ? 1.5 / ess : Inf
        else
            r > 0 ? only(mcse(inner; kind = mean, NO_MAXLAG...)) : Inf
        end
        ok = r > 0 && rhat < 1.01 && se <= target * r
        (ok || kept >= max_n) && return r, se, ok
        # The standard error falls as 1/√kept: 1.2 times the length that reaches the target,
        # at most twice this one, or twice while R̂ is too high, no point is inside or the
        # standard error is NaN (mcse of a window of constant fractions)
        grow = rhat < 1.01 && r > 0 && isfinite(se) ? 1.2 * (se / (target * r))^2 : 2.0
        kept = min(clamp(ceil(Int, grow * kept), kept + 1, 2kept), max_n)
    end
    return
end

# A coordinate hit-and-run chain in the coordinates `z` of a warmup, started at a uniform point
# of a ball inside the polytope. Each sweep moves every coordinate in turn; the `tracker`
# draws each move and keeps the statistic of the next body: `|z|²` for `volume`'s balls
# (`BallTracker`) and Gaussians (`GaussianTracker`) or `a ⋅ x` for `retained_fraction`'s
# halfspaces (`CutTracker`).
mutable struct CoordinateChain{T}
    const rng::Xoshiro
    const warmup::Warmup
    const z::Vector{Float64}
    const slack::Vector{Float64} # h - G z
    const tracker::T
    sweeps::Int
end

function CoordinateChain(rng, w::Warmup, r_in, make_tracker)
    z = ball_point!(rng, zeros(size(w.G, 2)), r_in)
    return CoordinateChain(rng, w, z, w.h .- w.G * z, make_tracker(z), 0)
end

monitor(c::CoordinateChain) = monitor(c.tracker)

# One sweep over the coordinates; returns the sum over its moves of the statistic `inside`,
# for the next body given by `next`: the number of moves that end inside it for balls and
# halfspaces, or the sum of the ratios of the next Gaussian to this one
function sweep!(c::CoordinateChain, next = -Inf)
    w = c.warmup
    z = c.z
    tr = c.tracker
    refresh = c.sweeps % SLACK_REFRESH == 0
    if refresh
        mul!(c.slack, w.G, z)
        c.slack .= w.h .- c.slack
    end
    start_sweep!(tr, z, refresh)
    c.sweeps += 1
    total = 0.0
    for j in eachindex(z)
        g = view(w.G, :, j)
        t = draw(tr, c.rng, chord(c.slack, g)..., z, j)
        moved!(tr, z, j, t)
        z[j] += t
        for i in eachindex(c.slack)
            c.slack[i] -= t * g[i]
        end
        total += inside(tr, next)
    end
    return total
end

# A move along coordinate `j` on the chord `[tmin, tmax]`, uniform on the part the tracker's
# body keeps
draw(tr, rng, tmin, tmax, z, j) = uniform(rng, restrict(tr, tmin, tmax, z, j)...)

# `K ∩ B(ρ)`: along coordinate `j` the ball allows `|z|² + 2 t zⱼ + t² ≤ ρ²`; a move is inside
# the next ball when `|z|² ≤ next`, the square of its radius
mutable struct BallTracker
    const radius2::Float64 # ρ², Inf for the polytope itself
    norm2::Float64 # |z|²
end

# A chain on `K ∩ B(ρ)` started in the ball of radius `r_in` inside `K`
BallChain(rng, w::Warmup, ρ, r_in) = CoordinateChain(rng, w, r_in, z -> BallTracker(ρ^2, sum(abs2, z)))

monitor(tr::BallTracker) = sqrt(tr.norm2)
start_sweep!(tr::BallTracker, z, refresh) = (tr.norm2 = sum(abs2, z); tr)
restrict(tr::BallTracker, tmin, tmax, z, j) = ball_chord(tmin, tmax, z[j], tr.norm2, tr.radius2)
moved!(tr::BallTracker, z, j, t) = (tr.norm2 += t * (2 * z[j] + t); tr)
inside(tr::BallTracker, next) = tr.norm2 <= next

# The polytope's chord `[tmin, tmax]` along coordinate `j` cut by the ball `|z|² ≤ ρ²`. The
# interval keeps `t = 0`: rounding can put `|z|²` above `ρ²`, where the ball's chord shrinks
# to `t = -zⱼ`, which may lie outside the polytope's chord
function ball_chord(tmin, tmax, zj, norm2, radius2)
    isfinite(radius2) || return tmin, tmax
    s = sqrt(max(zj^2 - norm2 + radius2, 0.0))
    return min(max(tmin, -zj - s), 0.0), max(min(tmax, -zj + s), 0.0)
end

# The truncated Gaussian `exp(-a |z|²)` on the polytope: along coordinate `j` a move `t` has
# density `exp(-a (zⱼ + t)²)` on the chord, a normal with mean `-zⱼ` and standard deviation
# `σ = 1/√(2a)` truncated to it. The statistic of a move is the ratio of the next Gaussian
# to this one, `exp((a - next)(|z|² - shift))`.
mutable struct GaussianTracker
    const a::Float64
    const σ::Float64
    shift::Float64
    norm2::Float64 # |z|²
end

# A chain on the Gaussian of `a` started in the ball of radius `r_in` inside `K`
GaussianChain(rng, w::Warmup, a, r_in) = CoordinateChain(rng, w, r_in, z -> GaussianTracker(a, 1 / sqrt(2a), 0.0, sum(abs2, z)))

# A chain on the Gaussian of `a` from the point of chain `c`, with a generator seeded from it
function continued(c::CoordinateChain{GaussianTracker}, a)
    tracker = GaussianTracker(a, 1 / sqrt(2a), 0.0, c.tracker.norm2)
    return CoordinateChain(Xoshiro(rand(c.rng, UInt64)), c.warmup, copy(c.z), copy(c.slack), tracker, c.sweeps)
end

monitor(tr::GaussianTracker) = sqrt(tr.norm2)
start_sweep!(tr::GaussianTracker, z, refresh) = (tr.norm2 = sum(abs2, z); tr)
moved!(tr::GaussianTracker, z, j, t) = (tr.norm2 += t * (2 * z[j] + t); tr)
inside(tr::GaussianTracker, next) = exp((tr.a - next) * (tr.norm2 - tr.shift))

function draw(tr::GaussianTracker, rng, tmin, tmax, z, j)
    σ = tr.σ
    t = -z[j] + σ * truncated_randn(rng, (tmin + z[j]) / σ, (tmax + z[j]) / σ)
    return clamp(t, tmin, tmax)
end

# The linear form `a ⋅ x = a ⋅ center + g ⋅ z`, with `g = transformᵀ a`, refreshed with the
# slacks; a move is inside the next body when `a ⋅ x ≤ next`
mutable struct CutTracker
    const g::Vector{Float64}
    const offset::Float64 # a ⋅ center
    gz::Float64 # g ⋅ z
end

# A chain on the polytope of `w` that tracks `a ⋅ x`, started in the ball of radius
# `minimum(h)` around the center
function CutChain(rng, w::Warmup, a)
    g = w.transform' * a
    return CoordinateChain(rng, w, minimum(w.h), z -> CutTracker(g, dot(a, w.center), dot(g, z)))
end

monitor(tr::CutTracker) = tr.offset + tr.gz
start_sweep!(tr::CutTracker, z, refresh) = (refresh && (tr.gz = dot(tr.g, z)); tr)
restrict(::CutTracker, tmin, tmax, z, j) = (tmin, tmax)
moved!(tr::CutTracker, z, j, t) = (tr.gz += t * tr.g[j]; tr)
inside(tr::CutTracker, next) = tr.gz <= next - tr.offset
