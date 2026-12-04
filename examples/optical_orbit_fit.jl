using Cowell, LinearAlgebra, Printf, Random

include(joinpath(@__DIR__, "common", "kepler_stm.jl"))

# Asteroid and observer use the same heliocentric inertial frame. The solar GM
# is 1 in canonical units, the observer follows a circular Earth-like orbit,
# and the measurements are geometric directions at their reception epochs.
const TIME_PER_DAY = 2π / 365.256
const ARCSEC_PER_RADIAN = 180 * 3600 / π

observer_position(time) = [cos(time), sin(time), 0.0]

function tangent_basis(direction)
    east = normalize(cross([0.0, 0.0, 1.0], direction))
    north = cross(direction, east)
    return hcat(east, north)
end

function synthetic_observations(initial, epochs, noise_arcsec)
    truth = propagate(kepler_stm!, initial, epochs)
    rng = MersenneTwister(732)
    return map(eachindex(epochs)) do index
        observer = observer_position(epochs[index])
        direction = normalize(truth.states[1:3, index] - observer)
        tangent_noise = (noise_arcsec / ARCSEC_PER_RADIAN) .* randn(rng, 2)
        measured = normalize(direction + tangent_basis(direction) * tangent_noise)
        (; observer, basis=tangent_basis(measured))
    end
end

function linearized_fit(initial, epochs, observations)
    augmented = vcat(initial, vec(Matrix{Float64}(I, 6, 6)))
    orbit = propagate(kepler_stm!, augmented, epochs; control=1:6)
    residual = zeros(2length(epochs))
    design = zeros(length(residual), 6)
    for (index, observation) in enumerate(observations)
        range_vector = orbit.states[1:3, index] - observation.observer
        distance = norm(range_vector)
        direction = range_vector / distance
        stm = reshape(view(orbit.states, 7:42, index), 6, 6)
        rows = 2index-1:2index
        residual[rows] .= -observation.basis' * direction
        direction_jacobian = (I - direction * direction') / distance
        design[rows, :] .= observation.basis' * direction_jacobian * view(stm, 1:3, :)
    end
    return residual, design
end

function differential_correction(initial, epochs, observations)
    estimate = copy(initial)
    # Solve for position and velocity corrections on comparable arc-length scales.
    scale = Diagonal(vcat(ones(3), fill(inv(last(epochs) - first(epochs)), 3)))
    max_iterations = 6
    for iteration in 0:max_iterations
        residual, design = linearized_fit(estimate, epochs, observations)
        rms = norm(residual) / sqrt(length(residual))
        @printf "Iteration %d   sky-plane RMS %8.3f arcsec per coordinate\n" iteration (rms * ARCSEC_PER_RADIAN)
        iteration == max_iterations && break
        correction = scale * ((design * scale) \ residual)
        norm(correction) < 1e-11 && break
        estimate += correction
    end
    return estimate
end

function sky_direction(initial, time)
    state = propagate(kepler_stm!, initial, [0.0, time]).states[:, end]
    return normalize(state[1:3] - observer_position(time))
end

function angular_error(model, truth)
    return atan(norm(cross(model, truth)), dot(model, truth)) * ARCSEC_PER_RADIAN
end

truth = [1.65, 0.35, 0.24, -0.22, 0.70, 0.12]
guess = truth + [0.004, -0.002, 0.003, -0.0015, 0.0025, -0.001]
epochs = collect(range(0.0, 45TIME_PER_DAY; length=18))
observations = synthetic_observations(truth, epochs, 0.25)

println("Optical orbit correction with 18 synthetic observations over 45 days")
fit = differential_correction(guess, epochs, observations)
forecast_time = 75TIME_PER_DAY
reference = sky_direction(truth, forecast_time)
@printf "Day-75 prediction error before fit   %8.3f arcsec\n" angular_error(sky_direction(guess, forecast_time), reference)
@printf "Day-75 prediction error after fit    %8.3f arcsec\n" angular_error(sky_direction(fit, forecast_time), reference)
