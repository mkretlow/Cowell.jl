# RADAU15: Everhart's Gauss–Radau method with IAS15-style step control.

# Gauss–Radau spacings and coefficient tables

# Interior Radau spacings on [0, 1] (Everhart's RA15 listing), used as
# starting values for the Newton refinement.
const SPACINGS = (0.05626256053692215, 0.18024069173689236, 0.35262471711316964,
                  0.54715362633055538, 0.73421017721541053, 0.88532094683909577,
                  0.97752061356128750)

# Roots of P₇ + P₈ on z = 2h − 1 (apart from z = −1), refined by Newton's
# method in a working precision at least that of Float64.
function radau_spacings(::Type{T}) where {T}
    S = eps(T) < eps(Float64) ? T : Float64
    spacings = map(S.(collect(SPACINGS))) do h
        for _ in 1:50
            z = 2h - 1
            p0, p1, d0, d1 = one(z), z, zero(z), one(z)
            for n in 2:8
                p0, p1 = p1, ((2n - 1) * z * p1 - (n - 1) * p0) / n
                d0, d1 = d1, ((2n - 1) * (p0 + z * d1) - (n - 1) * d0) / n
            end
            correction = (p1 + p0) / (2 * (d1 + d0))
            h -= correction
            abs(correction) <= eps(S) && break
        end
        h
    end
    return T.(spacings)
end

struct Tables{T}
    h::Vector{T}          # interior spacings h₁…h₇ (h₀ = 0)
    c::Matrix{T}          # b = c * g  (Newton → power coefficients)
    d::Matrix{T}          # g = d * b  (power → Newton coefficients)
    r::Matrix{T}          # r[j, i] = 1 / (hᵢ − hⱼ), j < i
    binomials::Matrix{T}  # binomial(i, j) for the predictor
    noise_gain::T         # Σ |weights| of the 7th divided difference (≈ 1.15e4)
end

function Tables(::Type{T}) where {T}
    h = radau_spacings(T)
    c = zeros(T, 7, 7); d = zeros(T, 7, 7); r = zeros(T, 7, 7)
    c[1, 1] = d[1, 1] = one(T)
    for i in 2:7, j in 1:i
        # Column i of c: coefficients of Πₘ₍ₘ<ᵢ₎ (h − hₘ) in powers hʲ⁻¹.
        c[j, i] = (j > 1 ? c[j - 1, i - 1] : zero(T)) - h[i - 1] * c[j, i - 1]
        # Column i of d: hⁱ⁻¹ in the Newton basis.
        d[j, i] = (j > 1 ? d[j - 1, i - 1] : zero(T)) + h[j] * d[j, i - 1]
    end
    for i in 2:7, j in 1:i-1
        r[j, i] = inv(h[i] - h[j])
    end
    binomials = T[binomial(i, j) for j in 1:7, i in 1:7]
    nodes = [zero(T); h]
    noise_gain = sum(inv(prod(abs(nodes[i] - nodes[j]) for j in 1:8 if j != i)) for i in 1:8)
    return Tables{T}(h, c, d, r, binomials, noise_gain)
end


# Integrator state, one step, and dense output

"""
    Integrator(Radau15(), force!, x, v, t; kwargs...)
    Integrator(Radau15(), rhs!, y, t; kwargs...)

RADAU15 integrator state (`Radau15()` may be omitted). Keywords:
- `epsilon`: accuracy parameter, the admitted size of the last series
  coefficient relative to the largest force (IAS15 convention). Default
  `1e-9 · (eps(T)/eps(Float64))^(2/5)`: 1e-9 for Float64, ≈ 5e-16 for
  Double64, ≈ 5e-17 for Float128, so that each type reaches its roundoff
  level with the same margin.
- `dt=nothing`: initial step size (positive); estimated if omitted.
- `adaptive=true`: `false` keeps steps of size `dt` (shortened at `tstop`).
- `dtmax=Inf`: largest step size.
- `maxiters=12`: corrector sweeps per trial step.
- `control=nothing`: indices of the components that enter step control and
  corrector convergence, e.g. `1:6` when a state-transition matrix is
  appended to a six-component state. Default: all.
- `direction=1`: sign of the step when `step!` is called without `tstop`.
"""
mutable struct RadauIntegrator{T,F,Second} <: AbstractIntegrator
    force!::F
    tables::Tables{T}
    # Current state: time t + t_low; position/state x and velocity v with
    # Kahan compensations (true value = x − x_comp).
    t::T
    t_low::T
    x::Vector{T}
    v::Vector{T}
    x_comp::Vector{T}
    v_comp::Vector{T}
    a0::Vector{T}
    a0_valid::Bool
    # Power (b) and Newton (g) coefficients of the trial step, its prediction
    # e, and the coefficients and prediction of the last accepted step.
    b::Matrix{T}
    g::Matrix{T}
    e::Matrix{T}
    b_last::Matrix{T}
    e_last::Matrix{T}
    # Copy of the last accepted step for dense output.
    step_t::T
    step_t_low::T
    step_dt::T
    step_x::Vector{T}
    step_v::Vector{T}
    step_a0::Vector{T}
    step_b::Matrix{T}
    # Step size: magnitude proposed for the next step, last accepted step.
    dt::T
    dt_last::T
    direction::T
    # Settings
    epsilon::T
    adaptive::Bool
    dtmax::T
    maxiters::Int
    control::Vector{Int}
    # Scratch: stage state, stage force, stage forces of the previous sweep.
    xs::Vector{T}
    vs::Vector{T}
    as::Vector{T}
    forces::Matrix{T}
    # Statistics
    evaluations::Int
    steps::Int
    rejected::Int
    stalls::Int
    # Noise detection from the step-size scaling of the criterion.
    ratio_last::T
    noise_ratio::T
end

function Integrator(::Radau15, force!, x::AbstractVector, v::AbstractVector, t::Real; kwargs...)
    T = float(promote_type(eltype(x), eltype(v), typeof(t)))
    length(x) == length(v) || throw(DimensionMismatch("x and v must have the same length"))
    return build(Val(true), force!, Vector{T}(x), Vector{T}(v), T(t); kwargs...)
end

function Integrator(::Radau15, rhs!, y::AbstractVector, t::Real; kwargs...)
    T = float(promote_type(eltype(y), typeof(t)))
    force! = (derivative, state, _, time) -> rhs!(derivative, state, time)
    return build(Val(false), force!, Vector{T}(y), T[], T(t); kwargs...)
end

# The error scales roughly like epsilon^(16/7); the roundoff level of a type is
# reached near epsilon ≈ eps(T)^(2/5). Keep Float64's margin for every type.
default_epsilon(::Type{T}) where {T} = T(1e-9) * (eps(T) / T(eps(Float64)))^(T(2) / 5)

function build(::Val{second}, force!, x::Vector{T}, v::Vector{T}, t::T; epsilon=default_epsilon(T),
               dt=nothing, adaptive::Bool=true, dtmax=Inf, maxiters::Integer=12,
               control=nothing, direction::Real=1) where {second,T}
    n = length(x)
    n > 0 || throw(ArgumentError("the state must be nonempty"))
    all(isfinite, x) && all(isfinite, v) && isfinite(t) ||
        throw(ArgumentError("the initial state and time must be finite"))
    epsilon > 0 || throw(ArgumentError("epsilon must be positive"))
    dtmax > 0 || throw(ArgumentError("dtmax must be positive"))
    !adaptive && dt === nothing && throw(ArgumentError("fixed steps require dt"))
    maxiters >= 2 || throw(ArgumentError("maxiters must be at least 2"))
    direction != 0 || throw(ArgumentError("direction must be nonzero"))
    control = control === nothing ? collect(1:n) : collect(Int, control)
    !isempty(control) && all(in(1:n), control) || throw(ArgumentError("invalid control indices"))
    z() = zeros(T, 7, n)
    integrator = RadauIntegrator{T,typeof(force!),second}(
        force!, Tables(T), t, zero(T), x, v, zero(x), zero(v), zero(x), false,
        z(), z(), z(), z(), z(),
        t, zero(T), zero(T), copy(x), copy(v), zero(x), z(),
        dt === nothing ? zero(T) : T(abs(dt)), zero(T), T(sign(direction)),
        T(epsilon), adaptive, T(dtmax), Int(maxiters), control,
        similar(x), similar(v), similar(x), z(),
        0, 0, 0, 0, zero(T), zero(T))
    dt === nothing && (integrator.dt = initial_step(integrator))
    isfinite(integrator.dt) && integrator.dt > 0 || throw(ArgumentError("dt must be finite and positive"))
    return integrator
end

"""
    current_time(integrator)

Time of the current state.
"""
current_time(integrator::RadauIntegrator) = integrator.t + integrator.t_low

"""
    current_state(integrator) -> (t, x, v)   # second order
    current_state(integrator) -> (t, y)      # first order

Copy of the current time and state.
"""
function current_state(integrator::RadauIntegrator{T,F,second}) where {T,F,second}
    x = integrator.x .- integrator.x_comp
    second || return (current_time(integrator), x)
    return (current_time(integrator), x, integrator.v .- integrator.v_comp)
end

function update_start_force!(integrator)
    if !integrator.a0_valid
        integrator.force!(integrator.a0, integrator.x, integrator.v, current_time(integrator))
        integrator.evaluations += 1
        all(isfinite, integrator.a0) || error("nonfinite derivative at t = $(current_time(integrator))")
        integrator.a0_valid = true
    end
end

# Starting step from the time scales |x|/|x′|, sqrt(|x|/|x″|) and |x′|/|x″|;
# the controller corrects it after the first step.
function initial_step(integrator::RadauIntegrator{T,F,second}) where {T,F,second}
    update_start_force!(integrator)
    x_norm, v_norm, a_norm = euclidean(integrator.x), euclidean(integrator.v), euclidean(integrator.a0)
    scales = second ? (x_norm / v_norm, sqrt(x_norm / a_norm), v_norm / a_norm) : (x_norm / a_norm,)
    scale = minimum(s -> isfinite(s) && s > 0 ? s : T(Inf), scales)
    return min(isfinite(scale) ? scale / 100 : T(1) / 1000, integrator.dtmax)
end

# Increments of x and v over the fraction `h` of a step of length `dt`, from
# the start values v0, a0 and the power coefficients b (component k).
@inline function increments(::Val{second}, b, a0, v0, k, h, dt) where {second}
    first, position = zero(h), zero(h)
    for j in 7:-1:1
        first = muladd(h, first, b[j, k] / (j + 1))
        second && (position = muladd(h, position, b[j, k] / ((j + 1) * (j + 2))))
    end
    dv = dt * h * muladd(h, first, a0[k])
    second || return (dv, zero(dv))
    dx = dt * h * muladd(dt * h, muladd(h, position, a0[k] / 2), v0[k])
    return (dx, dv)
end

"""
    step!(integrator; tstop=nothing) -> integrator

Take one accepted step, ending exactly at `tstop` if that is closer than the
proposed step. Rejected trial steps are repeated internally. Without `tstop`
the step goes in the integrator's `direction`.
"""
function step!(integrator::RadauIntegrator{T,F,second}; tstop=nothing) where {T,F,second}
    (; tables, x, v, x_comp, v_comp, a0, b, g, e, b_last, e_last, xs, vs, as, control) = integrator
    safety = T(1) / 4
    if tstop !== nothing
        isfinite(tstop) || throw(ArgumentError("tstop must be finite"))
        remaining = (T(tstop) - integrator.t) - integrator.t_low
        iszero(remaining) && return integrator
        integrator.direction = sign(remaining)
    end
    while true
        # Trial step, clipped to tstop.
        dt = integrator.direction * integrator.dt
        clipped = false
        if tstop !== nothing
            remaining = (T(tstop) - integrator.t) - integrator.t_low
            if abs(remaining) <= abs(dt)
                dt, clipped = remaining, true
            end
        end
        update_start_force!(integrator)

        # Predictor (Everhart Eq. 13) plus the correction of the last step,
        # unless the step ratio makes the extrapolation meaningless.
        q = iszero(integrator.dt_last) ? zero(T) : dt / integrator.dt_last
        if integrator.steps > 0 && abs(q) <= 4
            for k in axes(b, 2), j in 1:7
                s = zero(T)
                for i in j:7
                    s = muladd(tables.binomials[j, i], b_last[i, k], s)
                end
                e[j, k] = q^j * s
                b[j, k] = e[j, k] + (b_last[j, k] - e_last[j, k])
            end
        else
            fill!(e, 0); fill!(b, 0)
        end
        for k in axes(b, 2), j in 1:7
            s = zero(T)
            for i in j:7
                s = muladd(tables.d[j, i], b[i, k], s)
            end
            g[j, k] = s
        end

        # Corrector: Gauss–Seidel sweeps over the seven stages, monitored on
        # the stage forces of the controlled components.
        status = :failed
        previous_error = error_estimate = T(Inf)
        for iteration in 1:integrator.maxiters
            max_change = max_force = zero(T)
            for i in 1:7
                h = tables.h[i]
                for k in eachindex(x)
                    dx, dv = increments(Val(second), b, a0, v, k, h, dt)
                    xs[k] = x[k] + (dx - x_comp[k])
                    second && (vs[k] = v[k] + (dv - v_comp[k]))
                end
                integrator.force!(as, xs, vs, integrator.t + (integrator.t_low + h * dt))
                integrator.evaluations += 1
                for k in control
                    iteration > 1 && (max_change = max(max_change, abs(as[k] - integrator.forces[i, k])))
                    integrator.forces[i, k] = as[k]
                    max_force = max(max_force, abs(as[k]))
                end
                for k in eachindex(x)
                    # Divided differences (Everhart Eqs. 4–5); update the
                    # power coefficients right away for the next stage.
                    gk = (as[k] - a0[k]) / h
                    for j in 1:i-1
                        gk = (gk - g[j, k]) * tables.r[j, i]
                    end
                    change = gk - g[i, k]
                    g[i, k] = gk
                    for j in 1:i
                        b[j, k] = muladd(tables.c[j, i], change, b[j, k])
                    end
                end
            end
            iteration == 1 && continue
            error_estimate = iszero(max_force) ? max_change : max_change / max_force
            isfinite(error_estimate) || break
            # Converged once the stage forces settle to a few roundoffs; b₇
            # then changes by less than its own noise (gain × force roundoff).
            if error_estimate <= 16eps(T)
                status = :converged
                break
            elseif iteration >= 3 && !(error_estimate < 4 * previous_error / 5)
                # Force noise (interpolated ephemerides, long sums): the
                # corrector has stopped improving. Accept if the noise is at
                # most sqrt(eps) relative to the force.
                status = error_estimate <= sqrt(eps(T)) ? :stalled : :failed
                break
            end
            previous_error = error_estimate
        end

        if status === :failed
            integrator.adaptive || error("corrector failed at t = $(current_time(integrator)), dt = $dt")
            reject!(integrator, abs(dt) / 2)
            continue
        end

        # Step criterion on the last coefficient (IAS15).
        proposal = abs(dt)
        if integrator.adaptive
            max_b = max_force = max_state = force_change = state_change = zero(T)
            for k in control
                max_b = max(max_b, abs(b[7, k]))
                max_force = max(max_force, abs(as[k]))
                max_state = max(max_state, abs(x[k]))
                force_change = max(force_change, abs(as[k] - a0[k]))
                state_change = max(state_change, abs(xs[k] - x[k]))
            end
            ratio = iszero(max_force) ? max_b : max_b / max_force
            # b₇ cannot be resolved below its noise. The stage forces carry
            # roundoff eps·(|a| + |∂a/∂x|·|x|): near a close encounter the
            # gradient term dominates by |x|/r. The gradient is estimated from
            # the step itself; a stalled corrector measures the noise directly.
            # Do not demand less than twice the resulting b₇ noise.
            gradient_term = iszero(state_change) || iszero(max_force) ? zero(T) :
                            force_change / state_change * max_state / max_force
            noise = 2 * tables.noise_gain * eps(T) * (1 + gradient_term)
            status === :stalled && (noise = max(noise, tables.noise_gain * error_estimate))
            target = max(integrator.epsilon, 2noise)
            proposal = ratio > 0 ? abs(dt) * (target / ratio)^(T(1) / 7) : abs(dt) / safety
            isfinite(proposal) || (proposal = abs(dt) / safety)
            # Lower bound from the time scale of the force and its first two
            # time derivatives (Pham, Rein & Spiegel 2024): τ = sqrt(2a² / (ȧ² + a·ä))
            # from b₁ and b₂, whose divided differences amplify force noise
            # ~100× less than b₇'s. Noise the corrector cannot see (ephemerides
            # evaluated at absolute Julian dates: identical stage times in every
            # sweep) keeps |b₇| at a fixed level and would shrink the step to
            # the time resolution. In normal operation the b₇ step is 0.13–1.0
            # times the time-scale step (rarely 0.01–0.08); at a noisy encounter
            # 0.001. The bound is 0.02 of the time-scale step.
            proposal = max(proposal, NOISE_GUARD * timescale_step(integrator, b, a0, control, dt))
            # Repeat only clearly oversized steps; the criterion is conservative.
            if proposal < safety * abs(dt)
                reject!(integrator, proposal)
                continue
            end
            # A step clipped at tstop does not limit the growth of the next one.
            reference = clipped ? max(abs(dt), integrator.dt) : abs(dt)
            proposal = min(proposal, reference / safety, integrator.dtmax)
            proposal > 4eps(abs(integrator.t)) ||
                error("step size below the time resolution at t = $(current_time(integrator))")
        end

        # Accept: keep the step for dense output, then advance.
        integrator.step_t, integrator.step_t_low, integrator.step_dt = integrator.t, integrator.t_low, dt
        integrator.step_x .= x .- x_comp
        second && (integrator.step_v .= v .- v_comp)
        copyto!(integrator.step_a0, a0)
        copyto!(integrator.step_b, b)
        for k in eachindex(x)
            dx, dv = increments(Val(second), b, a0, v, k, one(T), dt)
            x[k], x_comp[k] = kahan_add(x[k], x_comp[k], dx)
            second && ((v[k], v_comp[k]) = kahan_add(v[k], v_comp[k], dv))
        end
        all(isfinite, x) && all(isfinite, v) ||
            error("nonfinite state after the step at t = $(current_time(integrator))")
        if clipped
            integrator.t, integrator.t_low = T(tstop), zero(T)
        else
            integrator.t, integrator.t_low = two_sum(integrator.t, integrator.t_low + dt)
        end
        integrator.a0_valid = false
        copyto!(b_last, b)
        copyto!(e_last, e)
        integrator.dt_last = dt
        integrator.adaptive && (integrator.ratio_last = ratio_value(integrator, control))
        integrator.adaptive && (integrator.dt = proposal)
        integrator.steps += 1
        status === :stalled && (integrator.stalls += 1)
        return integrator
    end
end

function reject!(integrator, dt)
    integrator.rejected += 1
    dt > 4eps(abs(integrator.t)) && dt > floatmin(dt) ||
        error("step size below the time resolution at t = $(current_time(integrator))")
    integrator.dt = dt
    return
end

@inline function kahan_add(value, compensation, increment)
    y = increment - compensation
    sum = value + y
    return (sum, (sum - value) - y)
end

@inline function two_sum(a, b)
    s = a + b
    a′ = s - b
    return (s, (a - a′) + (b - (s - a′)))
end

"""
    evaluate!(x, v, integrator, t)
    evaluate!(y, integrator, t)

Write the state at time `t` inside the last accepted step (dense output) into
`x` and `v` (second order) or `y` (first order).
"""
function evaluate!(xout, vout, integrator::RadauIntegrator{T,F,second}, t) where {T,F,second}
    integrator.steps > 0 || throw(ArgumentError("no step has been taken"))
    dt = integrator.step_dt
    h = ((T(t) - integrator.step_t) - integrator.step_t_low) / dt
    -sqrt(eps(T)) <= h <= 1 + sqrt(eps(T)) || throw(DomainError(t, "outside the last step"))
    for k in eachindex(xout)
        dx, dv = increments(Val(second), integrator.step_b, integrator.step_a0,
                            integrator.step_v, k, h, dt)
        xout[k] = integrator.step_x[k] + dx
        second && (vout[k] = integrator.step_v[k] + dv)
    end
    return xout
end

evaluate!(yout, integrator::RadauIntegrator{T,F,false}, t) where {T,F} = evaluate!(yout, nothing, integrator, t)

# RADAU15 helpers for the generic propagation.
state_length(integrator::RadauIntegrator) = length(integrator.x)
function store_state!(positions, velocities, column, integrator::RadauIntegrator)
    positions[:, column] .= integrator.x .- integrator.x_comp
    velocities === nothing || (velocities[:, column] .= integrator.v .- integrator.v_comp)
    return
end
statistics(integrator::RadauIntegrator) = (; evaluations=integrator.evaluations, steps=integrator.steps,
                                           rejected=integrator.rejected, stalls=integrator.stalls)

# Criterion max|b₇| / max|a| of the step just accepted.
function ratio_value(integrator, control)
    max_b = max_force = zero(eltype(integrator.b))
    for k in control
        max_b = max(max_b, abs(integrator.b[7, k]))
        max_force = max(max_force, abs(integrator.as[k]))
    end
    return iszero(max_force) ? max_b : max_b / max_force
end

const NOISE_GUARD = 1 / 50

# Step from the time scale of the force (Pham, Rein & Spiegel 2024):
# τ = sqrt(2|a|² / (|ȧ|² + |a|·|ä|)) with ȧ = b₁/dt, ä = 2b₂/dt², scaled to the
# accuracy parameter as (7!·epsilon)^(1/7)·τ. Zero if undefined.
function timescale_step(integrator::RadauIntegrator{T}, b, a0, control, dt) where {T}
    acceleration = jerk = snap = zero(T)
    for k in control
        acceleration += a0[k]^2
        jerk += b[1, k]^2
        snap += b[2, k]^2
    end
    acceleration = sqrt(acceleration)
    jerk = sqrt(jerk) / abs(dt)
    snap = 2sqrt(snap) / dt^2
    denominator = jerk^2 + acceleration * snap
    iszero(denominator) && return zero(T)
    tau = sqrt(2acceleration^2 / denominator)
    step = tau * (5040 * integrator.epsilon)^(one(T) / 7)
    return isfinite(step) ? step : zero(T)
end
