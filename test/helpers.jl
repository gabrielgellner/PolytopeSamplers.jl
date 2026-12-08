# Helpers shared by the test files. `runtests.jl` includes this file, then one test file, into
# a module of its own for each file, so that names defined at the top of one file do not
# leak into the next; `stress.jl` includes it too.

using PolytopeSamplers
using PolytopeSamplers: ACHR, BilliardWalk, CoordinateHitAndRun, CRHMC, DikinWalk, HitAndRun, VaidyaWalk
using Test
using AbstractMCMC: AbstractMCMC

# Every sampler. A new sampler joins this tuple, which test/sampler.jl, test/correctness.jl
# and test/stress.jl run
const ALL_METHODS = (
    HitAndRun(), ACHR(), CoordinateHitAndRun(), CoordinateHitAndRun(scan = :random), BilliardWalk(),
    DikinWalk(), VaidyaWalk(), CRHMC(),
)

# Every mean within five Monte Carlo standard errors of the truth, every standard deviation
# within six
function moments_match(d, μ, σ)
    return all(@. abs(d.mean - μ) < 5 * d.mcse_mean) && all(@. abs(d.std - σ) < 6 * d.mcse_std)
end
