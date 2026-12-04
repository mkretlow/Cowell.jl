using Cowell, LinearAlgebra, Printf

# Circular restricted Sun–Jupiter problem in barycentric inertial coordinates.
# Units are km and s. Jupiter is spherical and the spacecraft is massless.
const SUN_GM = 1.3271244004e11
const JUPITER_GM = 1.26686534e8
const JUPITER_RADIUS = 71_492.0
const SEPARATION = 5.2 * 149_597_870.7
const JUPITER_FRACTION = JUPITER_GM / (SUN_GM + JUPITER_GM)
const ANGULAR_RATE = sqrt((SUN_GM + JUPITER_GM) / SEPARATION^3)
const DAY = 86_400.0

function primary_state(radius, time)
    sine, cosine = sincos(ANGULAR_RATE * time)
    position = radius .* [cosine, sine, 0.0]
    velocity = (radius * ANGULAR_RATE) .* [-sine, cosine, 0.0]
    return position, velocity
end

sun_state(time) = primary_state(-SEPARATION * JUPITER_FRACTION, time)
jupiter_state(time) = primary_state(SEPARATION * (1 - JUPITER_FRACTION), time)

function gravity!(acceleration, position, velocity, time)
    sun_offset = first(sun_state(time)) - position
    jupiter_offset = first(jupiter_state(time)) - position
    acceleration .= (SUN_GM / norm(sun_offset)^3) .* sun_offset .+
                    (JUPITER_GM / norm(jupiter_offset)^3) .* jupiter_offset
    return nothing
end

function jacobi_constant(position, velocity, time)
    rotation_velocity = ANGULAR_RATE .* [-position[2], position[1], 0.0]
    effective_potential = SUN_GM / norm(position - first(sun_state(time))) +
                          JUPITER_GM / norm(position - first(jupiter_state(time))) +
                          dot(rotation_velocity, rotation_velocity) / 2
    return 2effective_potential - sum(abs2, velocity - rotation_velocity)
end

# Specify a close-approach state and propagate in both directions. The added
# speed is the periapsis speed for an isolated Jupiter flyby with v∞ = 8 km/s.
jupiter_position, jupiter_velocity = jupiter_state(0)
periapsis_radius = 3JUPITER_RADIUS
periapsis_position = jupiter_position + [0.0, periapsis_radius, 0.0]
periapsis_velocity = jupiter_velocity + [sqrt(8.0^2 + 2JUPITER_GM / periapsis_radius), 0.0, 0.0]
times = collect(range(0, 6DAY; length=97))
incoming = propagate(gravity!, periapsis_position, periapsis_velocity, -times; dtmax=DAY / 4)
outgoing = propagate(gravity!, periapsis_position, periapsis_velocity, times; dtmax=DAY / 4)

function summarize_arc(arc)
    time = last(arc.times)
    position, velocity = arc.positions[:, end], arc.velocities[:, end]
    sun_position, sun_velocity = sun_state(time)
    _, jupiter_velocity = jupiter_state(time)
    energy = sum(abs2, velocity - sun_velocity) / 2 - SUN_GM / norm(position - sun_position)
    return (; relative_velocity=velocity - jupiter_velocity,
            heliocentric_energy=energy)
end

before, after = summarize_arc(incoming), summarize_arc(outgoing)
# atan with the cross and dot products avoids poor conditioning near 0° and 180°.
turn = atand(norm(cross(before.relative_velocity, after.relative_velocity)),
             dot(before.relative_velocity, after.relative_velocity))
reference = jacobi_constant(periapsis_position, periapsis_velocity, 0)
jacobi_drift = maximum(abs(jacobi_constant(position, velocity, time) - reference)
    for arc in (incoming, outgoing)
    for (time, position, velocity) in zip(arc.times, eachcol(arc.positions), eachcol(arc.velocities)))

@printf "Jupiter flyby at %.1f equatorial radii\n" (periapsis_radius / JUPITER_RADIUS)
@printf "Jupiter-relative velocity turn between −6 and +6 days    %8.2f deg\n" turn
@printf "Change in heliocentric specific orbital energy           %+8.3f km²/s²\n" (after.heliocentric_energy - before.heliocentric_energy)
@printf "Maximum Jacobi constant drift                             %8.2e km²/s²\n" jacobi_drift
