using Cowell, LinearAlgebra

oscillator!(acceleration, position, velocity, time) = (acceleration[1] = -position[1])
result = propagate(oscillator!, [1.0], [0.0], [0.0, 2π])
println("Harmonic oscillator after one period")
@show result.positions[:, end] result.velocities[:, end] result.stats

function kepler!(acceleration, position, velocity, time)
    radius_squared = dot(position, position)
    acceleration .= -position ./ (radius_squared * sqrt(radius_squared))
    return nothing
end

result = propagate(kepler!, [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 2π])
println("Circular Kepler orbit after one period")
@show result.positions[:, end] result.velocities[:, end] result.stats
