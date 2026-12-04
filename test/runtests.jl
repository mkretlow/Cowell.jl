using Test
using Cowell
using LinearAlgebra
using Random
using StaticArrays

# Shared models and analytic references.

function kepler!(acceleration, position, velocity, time)
    r2 = position[1]^2 + position[2]^2 + position[3]^2
    r3 = r2 * sqrt(r2)
    for i in 1:3
        acceleration[i] = -position[i] / r3
    end
    return nothing
end

# Kepler orbit with a = 1, mean motion 1 and perihelion on the x axis at t = 0.
perihelion_state(e) = ([1 - e, 0.0, 0.0], [0.0, sqrt((1 + e) / (1 - e)), 0.0])

function kepler_state(e, t)
    setprecision(128) do
        mean_anomaly, eccentricity = big(t), big(e)
        anomaly = mean_anomaly + eccentricity * sin(mean_anomaly)
        for _ in 1:60
            anomaly -= (anomaly - eccentricity * sin(anomaly) - mean_anomaly) /
                       (1 - eccentricity * cos(anomaly))
        end
        b, d = sqrt(1 - eccentricity^2), 1 - eccentricity * cos(anomaly)
        (Float64.([cos(anomaly) - eccentricity, b * sin(anomaly), 0]),
         Float64.([-sin(anomaly) / d, b * cos(anomaly) / d, 0]))
    end
end

@testset verbose=true "Cowell.jl" begin
    include("test_propagation.jl")
    include("test_interpolation.jl")
    include("test_robustness.jl")
    include("test_precision.jl")
    include("test_shampine_gordon.jl")
end
