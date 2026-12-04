# Propagation to epochs, generic over the integration methods.

"""
    propagate([method,] force!, x, v, epochs; interpolate=true, maxsteps=10^7, kwargs...)
    propagate([method,] rhs!, y, epochs; interpolate=true, maxsteps=10^7, kwargs...)

Integrate from `first(epochs)` through the monotone `epochs` (forward or
backward) with `method` (default [`Radau15`](@ref)). Returns
`(times, positions, velocities, stats)` for second-order and
`(times, states, stats)` for first-order systems, with one column per epoch.
`stats` holds `evaluations`, `steps` and `rejected`, plus method-specific
entries (`stalls` for RADAU15: steps accepted with a noise-limited corrector;
`order` for Shampine–Gordon: the order of the last step).

With `interpolate=true` the steps end only at the last epoch and the other
epochs are evaluated from the step polynomials; with `false` each epoch ends a
step. Other keywords as for [`Integrator`](@ref) and the method. The inputs are
not modified.
"""
propagate(force!, x::AbstractVector, v::AbstractVector, epochs::AbstractVector; kwargs...) =
    propagate(Radau15(), force!, x, v, epochs; kwargs...)
propagate(rhs!, y::AbstractVector, epochs::AbstractVector; kwargs...) =
    propagate(Radau15(), rhs!, y, epochs; kwargs...)
propagate(::IntegrationMethod, ::AbstractVector, ::AbstractVector, ::AbstractVector; kwargs...) =
    throw(ArgumentError("the second argument must be the force or right-hand-side function"))

function propagate(method::IntegrationMethod, force!, x::AbstractVector, v::AbstractVector,
                   epochs::AbstractVector; kwargs...)
    check_epochs(epochs)
    integrator, times, positions, velocities = propagate_epochs(Val(true), epochs; kwargs...) do options
        Integrator(method, force!, x, v, first(epochs); options...)
    end
    return (; times, positions, velocities, stats=statistics(integrator))
end

function propagate(method::IntegrationMethod, rhs!, y::AbstractVector, epochs::AbstractVector; kwargs...)
    check_epochs(epochs)
    integrator, times, states, _ = propagate_epochs(Val(false), epochs; kwargs...) do options
        Integrator(method, rhs!, y, first(epochs); options...)
    end
    return (; times, states, stats=statistics(integrator))
end

function check_epochs(epochs)
    isempty(epochs) && throw(ArgumentError("at least one epoch is required"))
    all(isfinite, epochs) || throw(ArgumentError("epochs must be finite"))
    return
end

function propagate_epochs(make, ::Val{second}, epochs; interpolate::Bool=true,
                          maxsteps::Integer=10^7, kwargs...) where {second}
    integrator = make(kwargs)
    T = typeof(current_time(integrator))
    times = collect(T, epochs)
    forward = last(times) >= first(times)
    issorted(times; rev=!forward) || throw(ArgumentError("epochs must be monotone"))
    n, count = state_length(integrator), length(times)
    positions = Matrix{T}(undef, n, count)
    velocities = second ? Matrix{T}(undef, n, count) : nothing
    next = 1
    while next <= count
        now = current_time(integrator)
        if times[next] == now
            store_state!(positions, velocities, next, integrator)
            next += 1
            continue
        end
        stats = statistics(integrator)
        stats.steps + stats.rejected < maxsteps || error("maxsteps exceeded at t = $now")
        step!(integrator; tstop=interpolate ? times[end] : times[next])
        if interpolate
            now = current_time(integrator)
            # Epochs strictly inside the step just taken.
            while next <= count && times[next] != now &&
                  (forward ? times[next] < now : times[next] > now)
                evaluate!(view(positions, :, next), second ? view(velocities, :, next) : nothing,
                          integrator, times[next])
                next += 1
            end
        end
    end
    return integrator, times, positions, velocities
end
