include(joinpath(@__DIR__, "rounded_billiard.jl"))
using Statistics: quantile
for S in (30, 60)
    P = food_web(S)
    tw = @elapsed w = warmup(Xoshiro(1), P)
    td = @elapsed r = sample_until_converged(Xoshiro(7), w; target_ess = 4000)
    d = r.diagnostics
    B, y0, rad, k, tsetup = rounded(P)
    res = rmeasure(B, y0, 2sqrt(k) * rad; seconds = 120.0)
    z = (res.mean .- d.mean) ./ sqrt.(res.mcse .^ 2 .+ d.mcse_mean .^ 2)
    @printf(
        "S = %d: dense warmup %.1f s, dense to ESS 4000 in %.0f s (converged %s); sparse setup %.1f s, %.3g ESS/s, R̂ %.3f, %.1f steps per ESS, %.0f reflections per step\n",
        S, tw, td, r.converged, tsetup, res.ess / res.seconds, res.rhat, res.steps_per_ess, res.reflections
    )
    @printf("   |z|: max %.2f, 95%% %.2f, share > 3 %.4f of %d\n", maximum(abs, z), quantile(abs.(z), 0.95), sum(abs.(z) .> 3) / length(z), length(z))
end
