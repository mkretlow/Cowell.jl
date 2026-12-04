# Force with multiplicative relative noise, as from interpolated ephemerides
# or long sums of perturbations.
function noisy_kepler(noise; seed=1)
    rng = Xoshiro(seed)
    return (a, x, v, t) -> begin
        kepler!(a, x, v, t)
        for i in 1:3
            a[i] *= 1 + noise * randn(rng)
        end
        return nothing
    end
end

const MASSES = (3.0, 4.0, 5.0)

# Pythagorean three-body problem (Burrau): close encounters, planar.
function pythagorean!(a, x, v, t)
    fill!(a, 0)
    for i in 1:3, j in i+1:3
        dx, dy = x[2j - 1] - x[2i - 1], x[2j] - x[2i]
        r3 = (dx^2 + dy^2)^(3 // 2)
        a[2i - 1] += MASSES[j] * dx / r3; a[2i] += MASSES[j] * dy / r3
        a[2j - 1] -= MASSES[i] * dx / r3; a[2j] -= MASSES[i] * dy / r3
    end
    return nothing
end

function pythagorean_energy(x, v)
    kinetic = sum(MASSES[i] * (v[2i - 1]^2 + v[2i]^2) / 2 for i in 1:3)
    potential = sum(MASSES[i] * MASSES[j] / hypot(x[2j - 1] - x[2i - 1], x[2j] - x[2i])
                    for i in 1:3 for j in i+1:3)
    return kinetic - potential
end

@testset "Robustness" begin
    x0, v0 = perihelion_state(0.5)

    @testset "Noisy force (noise $noise)" for noise in (1e-14, 1e-13, 1e-12)
        result = propagate(noisy_kepler(noise), x0, v0, [0.0, 4π])
        @test result.stats.stalls > 0
        @test maximum(abs, result.positions[:, end] - x0) < 1e3 * noise
        fixed = propagate(noisy_kepler(noise), x0, v0, [0.0, 2π]; dt=0.02, adaptive=false)
        @test maximum(abs, fixed.positions[:, end] - x0) < 1e3 * noise
    end

    @testset "Close encounters, epsilon = $epsilon" for epsilon in (1e-9, 1e-13)
        # Roundoff amplified near the encounters must not collapse the step.
        x_start, v_start = [1.0, 3.0, -2.0, -1.0, 1.0, -1.0], zeros(6)
        result = propagate(pythagorean!, x_start, v_start, [0.0, 20.0]; epsilon)
        energy = pythagorean_energy(result.positions[:, end], result.velocities[:, end])
        @test abs(energy / pythagorean_energy(x_start, v_start) - 1) < 1e-9
        @test result.stats.steps < 10_000
    end

    @testset "Close encounter with time-quantised ephemeris" begin
        # A planet whose position is computed from the absolute time JD0 + t,
        # as an ephemeris evaluated at Julian dates: the time quantisation
        # (4.7e-10 d) puts noise into the force that the corrector cannot see.
        # Without the time-scale bound the step collapsed at the encounter.
        gm_sun, jd0 = 2.959122082855911e-4, 2_460_000.5
        gm_planet, rate = gm_sun / 328_900.56, sqrt(gm_sun)
        planet(t) = (angle = rate * (jd0 + t); [cos(angle), sin(angle), 0.0])
        function ephemeris_force!(a, x, v, t)
            p = planet(t)
            d = p .- x
            a .= -gm_sun .* x ./ sqrt(sum(abs2, x))^3 .+ gm_planet .* (d ./ sqrt(sum(abs2, d))^3 .- p)
            return nothing
        end
        p = planet(30.0)
        x_encounter = p .+ [0.003, 0.004, 0.0]                     # 0.005 au from the planet
        v_encounter = rate .* [-p[2], p[1], 0.0] .+ 0.0046 .* [-0.8, 0.6, 0.1]   # ≈ 8 km/s relative
        radau = propagate(ephemeris_force!, x_encounter, v_encounter, [30.0, 0.0]; maxsteps=5000)
        adams = propagate(ShampineGordon(), ephemeris_force!, x_encounter, v_encounter, [30.0, 0.0];
                          rtol=1e-13, atol=1e-13)
        @test radau.stats.steps < 1000
        @test radau.positions[:, end] ≈ adams.positions[:, end] atol=1e-10
    end

    @testset "Step control on the state only" begin
        include(joinpath(@__DIR__, "..", "examples", "common", "kepler_stm.jl"))
        y0 = [x0; v0; vec(Matrix(1.0I, 6, 6))]
        all_components = propagate(kepler_stm!, y0, [0.0, 2π])
        state_only = propagate(kepler_stm!, y0, [0.0, 2π]; control=1:6)
        @test state_only.stats.evaluations < all_components.stats.evaluations
        @test state_only.states[1:6, end] ≈ [x0; v0] atol=1e-12
        @test state_only.states[7:end, end] ≈ all_components.states[7:end, end] rtol=1e-10
    end
end
