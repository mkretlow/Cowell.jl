# State layout is [position; velocity; vec(Φ)] with Φ a 6×6 STM.
function kepler_stm!(derivative, state, time)
    position = view(state, 1:3)
    velocity = view(state, 4:6)
    radius = norm(position)
    inverse_radius_cubed = inv(radius^3)
    derivative[1:3] .= velocity
    derivative[4:6] .= -inverse_radius_cubed .* position

    length(state) == 6 && return nothing
    stm = reshape(view(state, 7:42), 6, 6)
    stm_derivative = reshape(view(derivative, 7:42), 6, 6)
    acceleration_jacobian = inverse_radius_cubed * (3 * (position * position') / radius^2 - I)
    stm_derivative[1:3, :] .= view(stm, 4:6, :)
    mul!(view(stm_derivative, 4:6, :), acceleration_jacobian, view(stm, 1:3, :))
    return nothing
end
