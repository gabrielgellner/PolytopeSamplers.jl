# Exact HMC for a truncated Gaussian (Pakman & Paninski 2014), prototype for #182, against
# CoordinateHitAndRun with exact chord draws. Run from benchmark/ with a serialized Warmup of
# a food web (benchmark/scaling.jl's food_web, warmup(Xoshiro(1), P)):
#
#     julia --project=. -t1 gaussian_hmc/prototype.jl w30.jls 2000
#
# On the 30-species web (264 dimensions, 287 rows), a Gaussian centered at the warmup center
# with σ a fifth of each coordinate's range: exact HMC 5045 reflections per step, 12 ESS/s;
# CoordinateHitAndRun 469 ESS/s. With σ a fiftieth of the range: 434 reflections per step,
# 165 ESS/s against 591. Means agreed within 0.02 σ. Whitening by the Gaussian leaves the
# polytope badly conditioned, so trajectories reflect thousands of times.
#
# Pakman, A. & Paninski, L. (2014). Exact Hamiltonian Monte Carlo for truncated multivariate
# Gaussians. Journal of Computational and Graphical Statistics 23, 518–542.
# <https://doi.org/10.1080/10618600.2013.788448>
using PolytopeSamplers, Random, Serialization, Statistics, LinearAlgebra
using PolytopeSamplers: dimension, ZQuadratic, chord_density
w = deserialize(ARGS[1])
k = dimension(w)
r = ranges(w)
σ = max.((r[2] .- r[1]) ./ 5, 1e-6)
μ = w.center
t = GaussianTarget(w, μ, Diagonal(σ .^ 2) |> Matrix)
d = ZQuadratic(t)
Qz, gz = d.Q, d.g
zstar = -(Qz \ gz)
L = cholesky(Symmetric(Qz)).L
# w = Lᵀ (z - z*), z = z* + L⁻ᵀ w
Gw = w.G / L'
hw = w.h .- w.G * zstar
nr = [norm(view(Gw, i, :)) for i in axes(Gw, 1)]
Gw ./= nr; hw ./= nr
const GW = Gw; const HW = hw; const GGt = Gw * Gw'
println("k=$k m=$(length(hw)) mode inside: ", all(hw .> 0))

mutable struct S; w::Vector{Float64}; v::Vector{Float64}; Gb::Vector{Float64}; Gv::Vector{Float64}; refl::Int; end
function step!(rng, s, T)
    randn!(rng, s.v)
    mul!(s.Gb, GW, s.w); mul!(s.Gv, GW, s.v)
    nref = 0
    while true
        te, f = Inf, 0
        @inbounds for i in eachindex(HW)
            a, b, h = s.Gv[i], s.Gb[i], HW[i]
            u = hypot(a, b)
            u <= h && continue
            if b >= h && a > 0
                ti = 0.0
            else
                φ = atan(a, b)
                ti = mod(φ - acos(h / u), 2π)
            end
            if ti < te; te, f = ti, i; end
        end
        tt = min(te, T)
        sn, cs = sincos(tt)
        @inbounds for i in eachindex(s.w)
            wi, vi = s.w[i], s.v[i]
            s.w[i] = vi * sn + wi * cs; s.v[i] = vi * cs - wi * sn
        end
        @inbounds for i in eachindex(HW)
            a, b = s.Gv[i], s.Gb[i]
            s.Gb[i] = a * sn + b * cs; s.Gv[i] = a * cs - b * sn
        end
        te >= T && break
        T -= te
        a = s.Gv[f]
        s.v .-= 2a .* view(GW, f, :)
        @inbounds for i in eachindex(s.Gv); s.Gv[i] -= 2a * GGt[i, f]; end
        s.Gb[f] = HW[f]
        nref += 1
        nref % 50 == 0 && (mul!(s.Gb, GW, s.w); mul!(s.Gv, GW, s.v))
    end
    s.refl += nref
    return s
end
function run(rng, n, T)
    s = S(zeros(k), zeros(k), zeros(length(HW)), zeros(length(HW)), 0)
    # start at z = 0: w = Lᵀ(0 - z*)
    s.w .= L' * (-zstar)
    X = zeros(length(μ), n)
    for j in 1:n
        step!(rng, s, T)
        X[:, j] = w.center .+ w.transform * (zstar .+ L' \ s.w)
    end
    return X, s.refl / n
end
T = π / 2
run(Xoshiro(1), 10, T)
n = parse(Int, get(ARGS, 2, "2000"))
tm = @elapsed res = [run(Xoshiro(c), n, T) for c in 1:4]
chains = [first(r) for r in res]
viol = maximum(maximum(w.polytope.A * X .- w.polytope.b) for X in chains)
dg = diagnostics(chains)
println("exact HMC: $n steps x4, $(round(tm, digits=1)) s, reflections/step $(round(mean(last.(res)), digits=1)), min ESS $(round(dg.min_ess)), max R̂ $(round(dg.max_rhat, digits=3)), ESS/s $(round(dg.min_ess / tm, digits=1)), max violation $viol")
for nn in (n * 10,)
    sample(Xoshiro(1), t, CoordinateHitAndRun(), MCMCSerial(), 10, 4; progress = false)
    tm2 = @elapsed ch = sample(Xoshiro(1), t, CoordinateHitAndRun(), MCMCSerial(), nn, 4; progress = false, thinning = 1)
    d2 = diagnostics(ch)
    println("CHRR: $nn steps x4, $(round(tm2, digits=1)) s, min ESS $(round(d2.min_ess)), max R̂ $(round(d2.max_rhat, digits=3)), ESS/s $(round(d2.min_ess / tm2, digits=1))")
    m1 = mean(reduce(hcat, chains), dims = 2); m2 = mean(reduce(hcat, ch), dims = 2)
    println("max |mean diff| / σ: ", maximum(abs.(m1 .- m2) ./ max.(σ, 1e-12)))
end
