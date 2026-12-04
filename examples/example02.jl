using Cowell, LinearAlgebra

# A test particle in heliocentric coordinates, with a circular outer planet.
# The same callback can use a tabulated planetary ephemeris as its position input.
const SUN_GM = 1.0
const PLANET_GM = 1e-3
const PLANET_RADIUS = 5.2
const PLANET_RATE = sqrt((SUN_GM + PLANET_GM) / PLANET_RADIUS^3)

function perturbed_force!(acceleration, position, velocity, time)
    planet = PLANET_RADIUS .* [cos(PLANET_RATE * time), sin(PLANET_RATE * time), 0.0]
    relative = planet .- position
    sun_factor = -SUN_GM / norm(position)^3
    direct_factor = PLANET_GM / norm(relative)^3
    indirect_factor = -PLANET_GM / PLANET_RADIUS^3
    acceleration .= sun_factor .* position .+ direct_factor .* relative .+ indirect_factor .* planet
    return nothing
end

position, velocity = [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]
epochs = [0.0, 0.8, 2.5, 6.3, 10.1]
result = propagate(perturbed_force!, position, velocity, epochs)
for (time, xyz) in zip(result.times, eachcol(result.positions))
    println(time, "  ", xyz)
end
@show result.stats
