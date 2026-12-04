using Cowell, LinearAlgebra

function kepler!(acceleration, position, velocity, time)
    radius_squared = dot(position, position)
    acceleration .= -position ./ (radius_squared * sqrt(radius_squared))
    return nothing
end

specific_energy(position, velocity) = dot(velocity, velocity) / 2 - inv(norm(position))

eccentricity = 0.99
perihelion = 1 - eccentricity
position = [perihelion, 0.0, 0.0]
velocity = [0.0, sqrt((1 + eccentricity) / perihelion), 0.0]
initial_energy = specific_energy(position, velocity)
initial_angular_momentum = cross(position, velocity)

result = propagate(kepler!, position, velocity, [0.0, π, 2π])
final_position, final_velocity = result.positions[:, end], result.velocities[:, end]
aphelion_position_error = norm(result.positions[:, 2] - [-(1 + eccentricity), 0.0, 0.0])
perihelion_position_error = norm(final_position - position)
energy_drift = specific_energy(final_position, final_velocity) - initial_energy
angular_momentum_drift = norm(cross(final_position, final_velocity) - initial_angular_momentum)
@show aphelion_position_error perihelion_position_error energy_drift angular_momentum_drift result.stats
