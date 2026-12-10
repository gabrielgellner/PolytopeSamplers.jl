# Time and memory of warmup and sampling on food webs of growing size (#175): the phases of
# `warmup` (pruning, the slice, each rounding method), the sizes of the dense matrices, the
# effective samples per second of three samplers, `ranges` and `volume`.
#
#     just bench-scaling               # S = 15, 30, 60, 100, 200
#     just bench-scaling 15 30         # chosen sizes
#
# Each measurement runs in a Julia process of its own, so that its peak memory is its own,
# and is stopped when it exceeds BENCH_TIME_LIMIT seconds or BENCH_MEMORY_LIMIT GB of
# resident memory; the table then shows the limit. Processes use one Julia and one BLAS
# thread, as `benchmark/speed.jl` does. Timings changed by up to a factor of 2 under
# background load, so run it on a quiet machine; the sizes and the order of magnitude of the
# times are what decide among the issues of the Large food webs milestone.

using PolytopeSamplers
using PolytopeSamplers: dimension, nvars, round_slice!, warmup_slice
using LinearAlgebra: BLAS
using Printf: @sprintf
using Random: Xoshiro
using Serialization: deserialize, serialize

include(joinpath(@__DIR__, "..", "examples", "foodweb_study.jl"))

setting(name, default) = parse(typeof(default), get(ENV, name, string(default)))
const TIME_LIMIT = setting("BENCH_TIME_LIMIT", 1800.0)
const MEMORY_LIMIT = setting("BENCH_MEMORY_LIMIT", 12.0) # GB
const MAX_SECONDS = setting("BENCH_MAX_SECONDS", 60.0) # of sampling, per sampler
const TARGET_ESS = setting("BENCH_TARGET_ESS", 1000)
const MAX_CHAIN_BYTES = 2.0e9 # stored points per sampler run
const NCHAINS = 4
const ROUNDINGS = (:ellipsoid, :barrier, :samples)
const SAMPLERS = (("Billiard", BilliardWalk()), ("CHRR", CoordinateHitAndRun()), ("CRHMC", CRHMC()))

progress(args...) = (println(stderr, args...); flush(stderr))

# A food web of `S` species from examples/foodweb_study.jl, as in benchmark/speed.jl up to 60 species
function food_web(S)
    rng = Xoshiro(2026)
    web = generalized_cascade_network(rng, S, 0.15)
    x = pyramid_biomass(rng, web)
    S <= 60 && return feasible_food_web(rng, web, x).P
    # Above 60 species no draw of independent growth rates in 1000 gave a nonempty polytope;
    # the growth rates are those of a random point θ of the box with γ ≤ λ, r = -A(θ) x.
    coordinates = FoodWebPolytope(web, x, zeros(S)).coordinates
    index = Dict(c => k for (k, c) in enumerate(coordinates))
    θ = 5 .* rand(rng, length(coordinates))
    for (k, (kind, i, j)) in enumerate(coordinates)
        kind === :gain && (θ[k] = rand(rng) * θ[index[(:loss, j, i)]])
    end
    C = polytope(FoodWebPolytope(x, zeros(S), coordinates)).C
    return polytope(FoodWebPolytope(x, -(C * θ), coordinates))
end

# ── Measurements, each run in a child process ────────────────────────────────

# Each writes `key=value` lines to `out`; the parent adds the peak memory and the status.

# Compile a phase by running it once on the 15-species web before timing it
small_warmup(rounding = :ellipsoid) = warmup(Xoshiro(1), food_web(15); rounding)

function measure_slice(S, dir, out)
    small_warmup()
    P = food_web(S)
    serialize(joinpath(dir, "P$S.jls"), P)
    timings = Dict{Symbol, Float64}()
    s = warmup_slice(P; extremes = false, prune = true, optimizer = PolytopeSamplers.HiGHS.Optimizer, atol = 1.0e-8, timings)
    serialize(joinpath(dir, "slice$S.jls"), s)
    record(
        out; variables = nvars(P), inequalities = size(P.A, 1), equalities = size(P.C, 1),
        bounds = count(isfinite, P.lower) + count(isfinite, P.upper), rows = size(s.G, 1),
        dimension = size(s.T, 2), removed = s.removed, timings...
    )
    return
end

function measure_rounding(S, rounding, dir, out)
    P = deserialize(joinpath(dir, "P$S.jls"))
    s = deserialize(joinpath(dir, "slice$S.jls"))
    small_warmup(rounding)
    timings = Dict{Symbol, Float64}()
    w = round_slice!(Xoshiro(1), P, s, rounding, PolytopeSamplers.HiGHS.Optimizer; timings)
    save_warmup(joinpath(dir, "warmup$(S)_$rounding.jls"), w)
    record(out; radius = w.radius, timings...)
    return
end

function measure_sampler(S, name, path, out)
    w = load_warmup(path)
    method = Dict(SAMPLERS)[name]
    k = dimension(w)
    sample(Xoshiro(0), w, method, MCMCSerial(), 5, 2; progress = false) # compile
    # a pilot of about a tenth of MAX_SECONDS, then a run to about TARGET_ESS
    t = @elapsed sample(Xoshiro(1), w, method, MCMCSerial(), 10, NCHAINS; progress = false)
    cap = max(10, floor(Int, MAX_CHAIN_BYTES / (8 * NCHAINS * k)))
    p = clamp(round(Int, MAX_SECONDS / t), 10, cap) # 10 steps took t
    tp = @elapsed X = sample(Xoshiro(2), w, method, MCMCSerial(), p, NCHAINS; progress = false)
    essp = max(diagnostics(X).min_ess, 1.0)
    N = clamp(round(Int, p * TARGET_ESS / essp), p, max(p, min(cap, floor(Int, p * MAX_SECONDS / tp))))
    t = @elapsed X = sample(Xoshiro(3), w, method, MCMCSerial(), N, NCHAINS; progress = false)
    d = diagnostics(X)
    record(out; ess_per_second = d.min_ess / t, ess = d.min_ess, rhat = d.max_rhat, steps = N, seconds = t)
    return
end

function measure_ranges(S, path, out)
    ranges(small_warmup())
    w = load_warmup(path)
    t = @elapsed ranges(w)
    record(out; seconds = t)
    return
end

function measure_volume(S, path, out)
    volume(Xoshiro(1), small_warmup())
    w = load_warmup(path)
    t = @elapsed v = volume(Xoshiro(1), w)
    record(out; seconds = t, log_stderr = v.log_stderr)
    return
end

record(out; kwargs...) = foreach(((k, v),) -> println(out, k, "=", v), pairs(kwargs))

function child(args)
    BLAS.set_num_threads(1)
    task, S, dir = args[1], parse(Int, args[2]), args[3]
    open(args[end], "w") do out
        if task == "baseline"
            food_web(15)
        elseif task == "slice"
            measure_slice(S, dir, out)
        elseif task == "rounding"
            measure_rounding(S, Symbol(args[4]), dir, out)
        elseif task == "sampler"
            measure_sampler(S, args[4], args[5], out)
        elseif task == "ranges"
            measure_ranges(S, args[4], out)
        elseif task == "volume"
            measure_volume(S, args[4], out)
        end
        println(out, "maxrss=", Sys.maxrss() / 1.0e9)
    end
    return
end

# ── The parent: run children under limits and print the tables ──────────────

resident_gb(pid) = something(tryparse(Float64, strip(read(ignorestatus(`ps -o rss= -p $pid`), String))), 0.0) / 1.0e6

# Run one measurement in a child process; returns its `key => value` results, with
# `status` "ok", "time", "memory" or "error"
function run_child(args...)
    out = tempname()
    log = tempname()
    cmd = `$(Base.julia_cmd()) --project=$(Base.active_project()) -t 1 $(@__FILE__) child $args $out`
    proc = run(pipeline(cmd; stdout = log, stderr = log); wait = false)
    start = time()
    status = "ok"
    peak = 0.0
    while process_running(proc)
        peak = max(peak, resident_gb(getpid(proc)))
        if time() - start > TIME_LIMIT
            status = "time"
        elseif peak > MEMORY_LIMIT
            status = "memory"
        end
        if status != "ok"
            kill(proc)
            break
        end
        sleep(1)
    end
    wait(proc)
    status == "ok" && !success(proc) && (status = "error")
    results = Dict{String, Any}("status" => status, "elapsed" => time() - start, "peak" => peak)
    if isfile(out)
        for line in eachline(out)
            k, v = split(line, "="; limit = 2)
            results[k] = something(tryparse(Float64, v), v)
        end
    end
    status == "error" && progress("  failed; the last lines of its output:\n", join(last(readlines(log), 15), "\n"))
    return results
end

fmt_time(t) = t < 10 ? @sprintf("%.2g s", t) : t < 600 ? @sprintf("%.0f s", t) : @sprintf("%.0f min", t / 60)
fmt_gb(g) = @sprintf("%.2g", g)
group(n) = replace(string(round(Int, n)), r"(\d)(?=(\d{3})+$)" => s"\1 ")

function limited(r)
    r["status"] == "time" && return "> $(fmt_time(TIME_LIMIT))"
    r["status"] == "memory" && return "> $(fmt_gb(MEMORY_LIMIT)) GB"
    r["status"] == "error" && return "error"
    return nothing
end

# A cell with the time of `key` (or the whole run) and the peak memory
function time_cell(r, key = nothing)
    l = limited(r)
    l === nothing || return l
    t = key === nothing ? r["seconds"] : get(r, key, NaN)
    return string(fmt_time(t), ", ", fmt_gb(r["maxrss"]), " GB")
end

function rate_cell(r)
    l = limited(r)
    l === nothing || return l
    rate = r["ess_per_second"] >= 10 ? group(r["ess_per_second"]) : @sprintf("%.2g", r["ess_per_second"])
    cell = string(rate, ", ", fmt_gb(r["maxrss"]), " GB")
    return r["rhat"] < 1.01 ? cell : string(cell, " (R̂ ", round(r["rhat"]; digits = 2), ")")
end

dense_mb(rows, cols) = (mb = 8 * rows * cols / 1.0e6; mb < 10 ? @sprintf("%.2g", mb) : group(mb))

function main(sizes)
    progress("PolytopeSamplers ", pkgversion(PolytopeSamplers), ", Julia ", VERSION, ", ", Sys.cpu_info()[1].model, ", ", round(Sys.total_memory() / 2^30; digits = 1), " GiB")
    Sys.isunix() && progress("load average at start: ", round.(Sys.loadavg(); digits = 2))
    dir = mktempdir()
    baseline = run_child("baseline", "0", dir)
    progress("baseline (Julia, the package and a 15-species web): ", fmt_gb(baseline["maxrss"]), " GB")
    rows = map(sizes) do S
        progress("S = $S: slice")
        slice = run_child("slice", string(S), dir)
        rounds = Dict{Symbol, Any}()
        samplers = Dict{String, Any}()
        extra = Dict{String, Any}()
        if slice["status"] == "ok"
            for rounding in ROUNDINGS
                progress("S = $S: rounding $rounding")
                rounds[rounding] = run_child("rounding", string(S), dir, string(rounding))
            end
            chosen = findfirst(r -> rounds[r]["status"] == "ok", collect(ROUNDINGS))
            if chosen !== nothing
                path = joinpath(dir, "warmup$(S)_$(ROUNDINGS[chosen]).jls")
                extra["rounding"] = ROUNDINGS[chosen]
                for (name, _) in SAMPLERS
                    progress("S = $S: $name")
                    samplers[name] = run_child("sampler", string(S), dir, name, path)
                end
                for task in ("ranges", "volume")
                    progress("S = $S: $task")
                    extra[task] = run_child(task, string(S), dir, path)
                end
            end
        end
        (; S, slice, rounds, samplers, extra)
    end

    println("\nSizes of the food webs and of their dense matrices (MB):\n")
    println("| S | variables | inequalities | equalities | rows after pruning | dimension k | A | transform | G | G Gᵀ |")
    println("|---|---|---|---|---|---|---|---|---|---|")
    for r in rows
        s = r.slice
        haskey(s, "variables") || (println("| ", r.S, " | ", something(limited(s), "error"), " | | | | | | | | |"); continue)
        n, m, k, rows_ = s["variables"], s["inequalities"], s["dimension"], s["rows"]
        println(
            "| ", r.S, " | ", group(n), " | ", group(m), " | ", group(s["equalities"]), " | ", group(rows_), " | ", group(k), " | ",
            dense_mb(m, n), " | ", dense_mb(n, k), " | ", dense_mb(rows_, k), " | ", dense_mb(rows_, rows_), " |"
        )
    end

    println("\nWarmup phases, time and peak memory (GB, of which ", fmt_gb(baseline["maxrss"]), " GB is Julia and the package):\n")
    println("| S | pruning | slice | ellipsoid rounding | barrier rounding | sample rounding |")
    println("|---|---|---|---|---|---|")
    for r in rows
        s = r.slice
        l = limited(s)
        pruning = l === nothing ? fmt_time(s["prune"]) : l
        slice = l === nothing ? string(fmt_time(get(s, "chebyshev", 0.0) + get(s, "extremes", 0.0)), haskey(s, "extremes") ? " (extremes)" : "", ", ", fmt_gb(s["maxrss"]), " GB") : ""
        cells = [haskey(r.rounds, x) ? time_cell(r.rounds[x], "rounding") : "" for x in ROUNDINGS]
        println("| ", r.S, " | ", pruning, " | ", slice, " | ", join(cells, " | "), " |")
    end

    println("\nEffective samples per second and peak memory (GB), on the first rounding that finished; `ranges` and `volume` time and peak memory:\n")
    println("| S | rounding | ", join(first.(SAMPLERS), " | "), " | ranges | volume |")
    println("|---", "|---"^(length(SAMPLERS) + 3), "|")
    for r in rows
        haskey(r.extra, "rounding") || continue
        cells = [rate_cell(r.samplers[name]) for (name, _) in SAMPLERS]
        println("| ", r.S, " | ", r.extra["rounding"], " | ", join(cells, " | "), " | ", time_cell(r.extra["ranges"]), " | ", time_cell(r.extra["volume"]), " |")
    end
    Sys.isunix() && progress("load average at end: ", round.(Sys.loadavg(); digits = 2))
    return
end

if !isempty(ARGS) && ARGS[1] == "child"
    child(ARGS[2:end])
else
    main(isempty(ARGS) ? [15, 30, 60, 100, 200] : parse.(Int, ARGS))
end
