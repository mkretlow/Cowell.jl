using Cowell, LinearAlgebra, Printf, Statistics

# Earth-centered equatorial frame, with km and s as the base units.
const EARTH_GM = 398_600.4355
const EARTH_RADIUS = 6_378.1366
const EARTH_J2 = 1.08263e-3
const DAY = 86_400.0

function earth_gravity!(acceleration, position, velocity, time, j2)
    radius_squared = dot(position, position)
    radius = sqrt(radius_squared)
    z_fraction_squared = position[3]^2 / radius_squared
    central = -EARTH_GM / (radius_squared * radius)
    quadrupole = -central * (3j2 / 2) * EARTH_RADIUS^2 / radius_squared
    for component in eachindex(position)
        latitude_factor = 5z_fraction_squared - (component == 3 ? 3 : 1)
        acceleration[component] = (central + quadrupole * latitude_factor) * position[component]
    end
    return nothing
end

function ascending_node(position, velocity)
    plane_normal = cross(position, velocity)
    return atan(plane_normal[1], -plane_normal[2])
end

function fitted_nodal_rate(j2, position, velocity, epochs)
    force! = (acceleration, position, velocity, time) ->
        earth_gravity!(acceleration, position, velocity, time, j2)
    orbit = propagate(force!, position, velocity, epochs)
    node_angles = ascending_node.(eachcol(orbit.positions), eachcol(orbit.velocities))
    # Unwrap angles before fitting the secular trend across many orbital periods.
    angle_changes = mod.(diff(node_angles) .+ π, 2π) .- π
    unwrapped = cumsum(vcat(node_angles[1], angle_changes))
    days = orbit.times ./ DAY
    centered_days = days .- mean(days)
    return rad2deg(dot(centered_days, unwrapped .- mean(unwrapped)) / sum(abs2, centered_days))
end

semimajor_axis = EARTH_RADIUS + 700.0
inclination = deg2rad(98.0)
mean_motion = sqrt(EARTH_GM / semimajor_axis^3)
speed = semimajor_axis * mean_motion
position = [semimajor_axis, 0.0, 0.0]
velocity = speed .* [0.0, cos(inclination), sin(inclination)]
epochs = collect(0.0:300.0:4DAY)

measured_rate = fitted_nodal_rate(EARTH_J2, position, velocity, epochs)
kepler_rate = fitted_nodal_rate(0.0, position, velocity, epochs)
averaged_rate = rad2deg(-1.5 * mean_motion * EARTH_J2 *
                       (EARTH_RADIUS / semimajor_axis)^2 * cos(inclination)) * DAY
println("Nodal precession for a 700 km circular orbit at 98° inclination")
@printf "Integrated J₂ model        %+9.6f deg/day\n" measured_rate
@printf "First-order secular rate   %+9.6f deg/day\n" averaged_rate
@printf "Spherical Earth control   %+9.2e deg/day\n" kepler_rate
@printf "J₂ integration vs secular prediction   %5.2f %% difference\n" (100abs(measured_rate / averaged_rate - 1))
