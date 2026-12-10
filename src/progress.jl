# Progress of long streamed runs (#213): each chain records its kept points after every
# block, and whichever chain finds that `every` seconds have passed since the last report
# logs one for all chains, so that a run reports from inside its loops, also on one thread,
# and through the logging system, which a background run sends to a file.

struct Progress
    counts::Vector{Threads.Atomic{Int}} # points kept by each chain
    offsets::Vector{Threads.Atomic{Int}} # points a resumed chain had kept before this run
    starts::Vector{Threads.Atomic{Float64}} # when each chain started, 0 before
    ends::Vector{Threads.Atomic{Float64}} # when each chain finished, 0 before
    n::Int # points per chain
    thinning::Int
    serial::Bool # chains run one after another
    every::Float64 # seconds between reports
    start::Float64
    last::Threads.Atomic{Float64} # time of the last report
end

function Progress(nchains, n, thinning, serial, every)
    now = time()
    return Progress(
        [Threads.Atomic{Int}(0) for _ in 1:nchains], [Threads.Atomic{Int}(0) for _ in 1:nchains],
        [Threads.Atomic{Float64}(0.0) for _ in 1:nchains], [Threads.Atomic{Float64}(0.0) for _ in 1:nchains],
        n, thinning, serial, every, now, Threads.Atomic{Float64}(now),
    )
end

# The `progress` keyword: `false`, `true` (a report every 10 seconds) or seconds
function progress_interval(progress)
    progress === false && return nothing
    progress === true && return 10.0
    progress isa Real && progress > 0 || throw(ArgumentError("progress must be a Bool or a positive number of seconds, got $progress"))
    return Float64(progress)
end

# Points kept between reports of progress, which bounds the cost of reporting
const PROGRESS_BLOCK = 100

# Chain `j`, which had kept `start` points when this run began, has kept `done`
function report!(p::Progress, j, done, start)
    if p.starts[j][] == 0
        p.offsets[j][] = start
        p.starts[j][] = time()
    end
    p.counts[j][] = done
    now = time()
    done >= p.n && (p.ends[j][] = now)
    last = p.last[]
    if now - last >= p.every && Threads.atomic_cas!(p.last, last, now) === last
        log_progress(p, now)
    end
    return
end

function log_progress(p::Progress, now; final = false)
    counts = [c[] for c in p.counts]
    # steps per second of each chain from its start to its end or to now
    rates = map(eachindex(counts)) do j
        t0, t1 = p.starts[j][], p.ends[j][]
        t = (t1 > 0 ? t1 : now) - t0
        t0 > 0 && t > 0 ? (counts[j] - p.offsets[j][]) * p.thinning / t : 0.0
    end
    running = (rates .> 0) .& (counts .< p.n)
    remaining = (p.n .- counts) .* p.thinning
    eta = if !any(running)
        NaN
    elseif p.serial
        # the chains left run one after another at the rate of the running one
        sum(remaining) / sum(rates[running])
    else
        # the slowest chain sets the end
        maximum(remaining[j] / rates[j] for j in eachindex(rates) if running[j]; init = 0.0)
    end
    done = round(100 * sum(counts) / (p.n * length(counts)); digits = 1)
    chains = length(counts) == 1 ? "1 chain" : "$(length(counts)) chains"
    elapsed = format_seconds(now - p.start)
    # one line each in a log file
    steps_per_second = join(round.(Int, rates), ", ")
    points = join(counts, ", ")
    if final
        @info "PolytopeSamplers: $chains of $(p.n) points in $elapsed" steps_per_second
    else
        @info "PolytopeSamplers: $done% of $chains of $(p.n) points, $elapsed elapsed, about $(format_seconds(eta)) left" points steps_per_second
    end
    return
end

function format_seconds(t)
    isfinite(t) || return "unknown time"
    t < 120 && return "$(round(Int, t)) s"
    t < 7200 && return "$(round(Int, t / 60)) min"
    t < 172800 && return "$(round(t / 3600; digits = 1)) h"
    return "$(round(t / 86400; digits = 1)) days"
end
