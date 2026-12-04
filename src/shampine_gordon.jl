# Shampine–Gordon: variable-order Adams PECE (DE/STEP/INTRP).

# Port of Shampine & Gordon's DE/STEP/INTRP (netlib `ode`, double precision),
# statement by statement; variable names follow the Fortran. STEP advances one
# step with the modified divided-difference form of the Adams PECE formulas and
# local extrapolation, choosing order (1–12) and step size so that the local
# error per unit step stays below eps; INTRP evaluates the interpolating
# polynomial of the last step.

# Error-estimate coefficients γ*ₖ and powers of two (STEP data statements).
const SG_GSTR = (0.500, 0.0833, 0.0417, 0.0264, 0.0188, 0.0143, 0.0114, 0.00936,
                 0.00789, 0.00679, 0.00592, 0.00524, 0.00468)

mutable struct ShampineGordonIntegrator{T,F,Second} <: AbstractIntegrator
    rhs!::F                 # first-order right-hand side on the full state
    n::Int                  # positions (second order) or state length
    x::T                    # current time
    y::Vector{T}            # state; second order: [position; velocity]
    yp::Vector{T}
    p::Vector{T}
    wt::Vector{T}
    controlled::Vector{Bool}
    phi::Matrix{T}          # modified divided differences, neqn × 16
    psi::Vector{T}
    alpha::Vector{T}
    beta::Vector{T}
    sig::Vector{T}
    v::Vector{T}
    w::Vector{T}
    g::Vector{T}
    h::T
    hold::T
    k::Int
    kold::Int
    ns::Int
    start::Bool
    phase1::Bool
    nornd::Bool
    relerr::T
    abserr::T
    dt::T                   # initial step guess (0: from tstop or time scale)
    dtmax::T
    direction::T
    # INTRP scratch
    gi::Vector{T}
    wi::Vector{T}
    rho::Vector{T}
    yout::Vector{T}
    ypout::Vector{T}
    # Statistics
    evaluations::Int
    steps::Int
    rejected::Int
    low_order_steps::Int
    stiff_warned::Bool
end

function Integrator(::ShampineGordon, force!, x::AbstractVector, v::AbstractVector, t::Real; kwargs...)
    T = float(promote_type(eltype(x), eltype(v), typeof(t)))
    n = length(x)
    length(v) == n || throw(DimensionMismatch("x and v must have the same length"))
    position, velocity, acceleration = zeros(T, n), zeros(T, n), zeros(T, n)
    rhs! = function (derivative, state, time)
        @inbounds for i in 1:n
            position[i] = state[i]
            velocity[i] = state[n + i]
        end
        force!(acceleration, position, velocity, time)
        @inbounds for i in 1:n
            derivative[i] = velocity[i]
            derivative[n + i] = acceleration[i]
        end
        return nothing
    end
    return build_shampine_gordon(Val(true), rhs!, n, [Vector{T}(x); Vector{T}(v)], T(t); kwargs...)
end

function Integrator(::ShampineGordon, rhs!, y::AbstractVector, t::Real; kwargs...)
    T = float(promote_type(eltype(y), typeof(t)))
    return build_shampine_gordon(Val(false), rhs!, length(y), Vector{T}(y), T(t); kwargs...)
end

# Default tolerance: 1e-12 for Float64, the same multiple of eps for other types.
default_tolerance(::Type{T}) where {T} = T(1e-12) * (eps(T) / T(eps(Float64)))

function build_shampine_gordon(::Val{second}, rhs!, n, y::Vector{T}, t::T; rtol=default_tolerance(T),
                               atol=default_tolerance(T), dt=nothing, dtmax=Inf, control=nothing,
                               direction::Real=1) where {second,T}
    neqn = length(y)
    n > 0 || throw(ArgumentError("the state must be nonempty"))
    all(isfinite, y) && isfinite(t) || throw(ArgumentError("the initial state and time must be finite"))
    rtol >= 0 && atol >= 0 && max(rtol, atol) > 0 ||
        throw(ArgumentError("rtol and atol must be nonnegative, and one of them positive"))
    dtmax > 0 || throw(ArgumentError("dtmax must be positive"))
    direction != 0 || throw(ArgumentError("direction must be nonzero"))
    dt === nothing || (isfinite(dt) && dt > 0) || throw(ArgumentError("dt must be finite and positive"))
    control = control === nothing ? collect(1:n) : collect(Int, control)
    !isempty(control) && all(in(1:n), control) || throw(ArgumentError("invalid control indices"))
    controlled = falses(neqn)
    for i in control
        controlled[i] = true
        second && (controlled[n + i] = true)
    end
    z(m) = zeros(T, m)
    return ShampineGordonIntegrator{T,typeof(rhs!),second}(
        rhs!, n, t, y, z(neqn), z(neqn), z(neqn), collect(controlled), zeros(T, neqn, 16),
        z(13), z(13), z(13), z(13), z(13), z(13), z(13),
        zero(T), zero(T), 0, 0, 0, true, true, true, T(rtol), T(atol),
        dt === nothing ? zero(T) : T(dt), T(dtmax), T(sign(direction)),
        z(13), z(13), z(13), z(neqn), z(neqn), 0, 0, 0, 0, false)
end

function sg_derivative!(integrator, yp, y, x)
    integrator.rhs!(yp, y, x)
    integrator.evaluations += 1
    all(isfinite, yp) || error("nonfinite derivative at t = $x")
    return
end

current_time(integrator::ShampineGordonIntegrator) = integrator.x

function current_state(integrator::ShampineGordonIntegrator{T,F,second}) where {T,F,second}
    second || return (integrator.x, copy(integrator.y))
    n = integrator.n
    return (integrator.x, integrator.y[1:n], integrator.y[n+1:2n])
end

# Starting guess when neither dt nor tstop is given: the state's time scale.
# STEP reduces it to 0.25·sqrt(eps/|y′/wt|) when that is smaller.
function sg_initial_guess(integrator::ShampineGordonIntegrator{T}) where {T}
    integrator.dt > 0 && return integrator.dt
    sg_derivative!(integrator, integrator.yp, integrator.y, integrator.x)
    scale = euclidean(integrator.y) / euclidean(integrator.yp)
    return isfinite(scale) && scale > 0 ? scale : one(T)
end

function step!(integrator::ShampineGordonIntegrator{T}; tstop=nothing) where {T}
    fouru = 4eps(T)
    x = integrator.x
    clipped = false
    if tstop !== nothing
        isfinite(tstop) || throw(ArgumentError("tstop must be finite"))
        remaining = T(tstop) - x
        iszero(remaining) && return integrator
        if sign(remaining) != integrator.direction
            integrator.direction = sign(remaining)
            integrator.start = true                 # DE restarts on a direction change
        end
        if abs(remaining) < fouru * abs(x)
            # DE: a gap below the time resolution is bridged by an Euler step.
            sg_derivative!(integrator, integrator.yp, integrator.y, x)
            integrator.y .+= remaining .* integrator.yp
            integrator.x = T(tstop)
            integrator.start = true
            return integrator
        end
    end
    if integrator.start
        guess = tstop === nothing ? sg_initial_guess(integrator) :
                (integrator.dt > 0 ? integrator.dt : max(abs(T(tstop) - x), fouru * abs(x)))
        integrator.h = integrator.direction * guess
    end
    h = integrator.direction * min(abs(integrator.h), integrator.dtmax)
    if tstop !== nothing && abs(T(tstop) - x) <= abs(h)
        h, clipped = T(tstop) - x, true            # DE: h = sign(min(|h|, |tend − x|), h)
    end

    # Error weights (DE); components outside `control` do not enter the norms.
    eps_value = max(integrator.relerr, integrator.abserr)
    releps, abseps = integrator.relerr / eps_value, integrator.abserr / eps_value
    for l in eachindex(integrator.y)
        integrator.wt[l] = integrator.controlled[l] ? releps * abs(integrator.y[l]) + abseps : T(Inf)
        iszero(integrator.wt[l]) &&
            error("zero error weight for component $l at t = $x: use atol > 0 for components that vanish")
    end

    integrator.h = h
    crash, eps_new = sg_step!(integrator, eps_value)
    if crash
        if eps_new > eps_value
            error("tolerances too small for the working precision at t = $x; " *
                  "use rtol and atol at least $(eps_new * releps) and $(eps_new * abseps)")
        end
        error("step size below the time resolution at t = $x")
    end
    if clipped && integrator.hold == h
        integrator.x = T(tstop)                     # land exactly on tstop
    end
    integrator.steps += 1
    # DE's stiffness test: order ≤ 4 for 50 consecutive steps.
    integrator.low_order_steps = integrator.kold > 4 ? 0 : integrator.low_order_steps + 1
    if integrator.low_order_steps >= 50 && !integrator.stiff_warned
        integrator.stiff_warned = true
        @warn "ShampineGordon: order ≤ 4 for 50 steps; the equations appear stiff at t = $(integrator.x)"
    end
    return integrator
end

# Subroutine STEP. Advances integrator.x by integrator.h (possibly reduced) and
# sets the step proposed for the next call. Returns (crash, eps).
function sg_step!(ig::ShampineGordonIntegrator{T}, eps_value::T) where {T}
    (; y, yp, p, wt, phi, psi, alpha, beta, sig, v, w, g) = ig
    neqn = length(y)
    twou = 2eps(T)
    fouru = 2twou
    x, h = ig.x, ig.h
    if abs(h) < fouru * abs(x)
        ig.h = copysign(fouru * abs(x), h)
        return (true, eps_value)
    end
    p5eps = eps_value / 2
    round = zero(T)
    for l in 1:neqn
        round += (y[l] / wt[l])^2
    end
    round = twou * sqrt(round)
    if p5eps < round
        return (true, 2round * (1 + fouru))
    end
    g[1], g[2], sig[1] = one(T), one(T) / 2, one(T)
    if ig.start
        # Initialise: first derivative, starting step and order one.
        sg_derivative!(ig, yp, y, x)
        total = zero(T)
        for l in 1:neqn
            phi[l, 1] = yp[l]
            phi[l, 2] = zero(T)
            total += (yp[l] / wt[l])^2
        end
        total = sqrt(total)
        absh = abs(h)
        eps_value < 16total * h * h && (absh = sqrt(eps_value / total) / 4)
        h = copysign(max(absh, fouru * abs(x)), h)
        ig.hold = zero(T)
        ig.k, ig.kold = 1, 0
        ig.start = false
        ig.phase1 = true
        ig.nornd = true
        if p5eps <= 100round
            ig.nornd = false
            phi[:, 15] .= zero(T)
        end
    end
    ifail = 0
    while true
        k, kold, ns = ig.k, ig.kold, ig.ns
        kp1, kp2, km1, km2 = k + 1, k + 2, k - 1, k - 2
        # Coefficients for the current step size (block 100–199).
        h != ig.hold && (ns = 0)
        ns <= kold && (ns += 1)
        nsp1 = ns + 1
        if k >= ns
            beta[ns] = one(T)
            alpha[ns] = one(T) / ns
            temp1 = h * ns
            sig[nsp1] = one(T)
            for i in nsp1:k
                im1 = i - 1
                temp2 = psi[im1]
                psi[im1] = temp1
                beta[i] = beta[im1] * psi[im1] / temp2
                temp1 = temp2 + h
                alpha[i] = h / temp1
                sig[i + 1] = i * alpha[i] * sig[i]
            end
            psi[k] = temp1
            if ns <= 1
                for iq in 1:k
                    v[iq] = one(T) / (iq * (iq + 1))
                    w[iq] = v[iq]
                end
            else
                if k > kold
                    v[k] = one(T) / (k * kp1)
                    for j in 1:ns-2
                        i = k - j
                        v[i] -= alpha[j + 1] * v[i + 1]
                    end
                end
                temp5 = alpha[ns]
                for iq in 1:kp1-ns
                    v[iq] -= temp5 * v[iq + 1]
                    w[iq] = v[iq]
                end
                g[nsp1] = w[1]
            end
            for i in ns+2:kp1
                temp6 = alpha[i - 1]
                for iq in 1:kp2-i
                    w[iq] -= temp6 * w[iq + 1]
                end
                g[i] = w[1]
            end
        end
        ig.ns = ns
        # Predict (block 199–250).
        for i in nsp1:k
            for l in 1:neqn
                phi[l, i] *= beta[i]
            end
        end
        for l in 1:neqn
            phi[l, kp2] = phi[l, kp1]
            phi[l, kp1] = zero(T)
            p[l] = zero(T)
        end
        for j in 1:k
            i = kp1 - j
            temp2 = g[i]
            for l in 1:neqn
                p[l] += temp2 * phi[l, i]
                phi[l, i] += phi[l, i + 1]
            end
        end
        if !ig.nornd
            for l in 1:neqn
                tau = h * p[l] - phi[l, 15]
                p[l] = y[l] + tau
                phi[l, 16] = (p[l] - y[l]) - tau
            end
        else
            for l in 1:neqn
                p[l] = y[l] + h * p[l]
            end
        end
        xold = x
        x += h
        absh = abs(h)
        sg_derivative!(ig, yp, p, x)
        # Error estimates at orders k−2, k−1, k and the local error.
        erkm2 = erkm1 = erk = zero(T)
        for l in 1:neqn
            temp3 = one(T) / wt[l]
            temp4 = yp[l] - phi[l, 1]
            km2 > 0 && (erkm2 += ((phi[l, km1] + temp4) * temp3)^2)
            km2 >= 0 && (erkm1 += ((phi[l, k] + temp4) * temp3)^2)
            erk += (temp4 * temp3)^2
        end
        km2 > 0 && (erkm2 = absh * sig[km1] * T(SG_GSTR[km2]) * sqrt(erkm2))
        km2 >= 0 && (erkm1 = absh * sig[k] * T(SG_GSTR[km1]) * sqrt(erkm1))
        temp5 = absh * sqrt(erk)
        err = temp5 * (g[k] - g[kp1])
        erk = temp5 * sig[kp1] * T(SG_GSTR[k])
        knew = k
        if km2 > 0
            max(erkm1, erkm2) <= erk && (knew = km1)
        elseif km2 == 0
            erkm1 <= erk / 2 && (knew = km1)
        end
        if err <= eps_value
            # Successful step: correct, evaluate, update differences (block 400).
            ig.kold = k
            ig.hold = h
            temp1 = h * g[kp1]
            if !ig.nornd
                for l in 1:neqn
                    rho = temp1 * (yp[l] - phi[l, 1]) - phi[l, 16]
                    yl = p[l] + rho
                    phi[l, 15] = (yl - p[l]) - rho
                    y[l] = yl
                end
            else
                for l in 1:neqn
                    y[l] = p[l] + temp1 * (yp[l] - phi[l, 1])
                end
            end
            sg_derivative!(ig, yp, y, x)
            for l in 1:neqn
                phi[l, kp1] = yp[l] - phi[l, 1]
                phi[l, kp2] = phi[l, kp1] - phi[l, kp2]
            end
            for i in 1:k, l in 1:neqn
                phi[l, i] += phi[l, kp1]
            end
            # Order for the next step (blocks 440–455).
            erkp1 = zero(T)
            (knew == km1 || k == 12) && (ig.phase1 = false)
            raise = lower = false
            if ig.phase1
                raise = true
            elseif knew == km1
                lower = true
            elseif kp1 <= ns
                for l in 1:neqn
                    erkp1 += (phi[l, kp2] / wt[l])^2
                end
                erkp1 = absh * T(SG_GSTR[kp1]) * sqrt(erkp1)
                if k > 1
                    if erkm1 <= min(erk, erkp1)
                        lower = true
                    elseif !(erkp1 >= erk || k == 12)
                        raise = true
                    end
                elseif !(erkp1 >= erk / 2)
                    raise = true
                end
            end
            if raise
                k, erk = kp1, erkp1
            elseif lower
                k, erk = km1, erkm1
            end
            ig.k = k
            # Step size for the next step (block 460).
            hnew = h + h
            if !ig.phase1 && p5eps < erk * T(2)^(k + 1)
                hnew = h
                if p5eps < erk
                    r = (p5eps / erk)^(one(T) / (k + 1))
                    hnew = absh * max(one(T) / 2, min(T(9) / 10, r))
                    hnew = copysign(max(hnew, fouru * abs(x)), h)
                end
            end
            ig.x, ig.h = x, hnew
            ig.rejected += ifail
            return (false, eps_value)
        end
        # Failed step: restore x, φ and ψ, reduce step and order (block 300).
        ig.phase1 = false
        x = xold
        for i in 1:k
            temp1 = one(T) / beta[i]
            for l in 1:neqn
                phi[l, i] = temp1 * (phi[l, i] - phi[l, i + 1])
            end
        end
        for i in 2:k
            psi[i - 1] = psi[i] - h
        end
        ifail += 1
        temp2 = one(T) / 2
        if ifail >= 3
            ifail > 3 && p5eps < erk / 4 && (temp2 = sqrt(p5eps / erk))
            knew = 1
        end
        h *= temp2
        ig.k = knew
        if abs(h) < fouru * abs(x)
            ig.x = x
            ig.h = copysign(fouru * abs(x), h)
            ig.rejected += ifail
            return (true, 2eps_value)
        end
    end
end

"""
    evaluate!(x, v, integrator::ShampineGordonIntegrator, t)

Dense output of the Shampine–Gordon integrator (subroutine INTRP) inside the
last step.
"""
function evaluate!(xout, vout, ig::ShampineGordonIntegrator{T,F,second}, t) where {T,F,second}
    ig.kold > 0 || throw(ArgumentError("no step has been taken"))
    (; phi, psi, gi, wi, rho, yout, ypout, y) = ig
    hi = T(t) - ig.x
    s = hi / ig.hold
    -1 - sqrt(eps(T)) <= s <= sqrt(eps(T)) || throw(DomainError(t, "outside the last step"))
    ki = ig.kold + 1
    kip1 = ki + 1
    for i in 1:ki
        wi[i] = one(T) / i
    end
    gi[1] = rho[1] = one(T)
    term = zero(T)
    for j in 2:ki
        psijm1 = psi[j - 1]
        gamma = (hi + term) / psijm1
        eta = hi / psijm1
        for i in 1:kip1-j
            wi[i] = gamma * wi[i] - eta * wi[i + 1]
        end
        gi[j] = wi[1]
        rho[j] = gamma * rho[j - 1]
        term = psijm1
    end
    fill!(yout, zero(T)); fill!(ypout, zero(T))
    for j in 1:ki
        i = kip1 - j
        for l in eachindex(yout)
            yout[l] += gi[i] * phi[l, i]
            ypout[l] += rho[i] * phi[l, i]
        end
    end
    n = ig.n
    for l in eachindex(xout)
        xout[l] = y[l] + hi * yout[l]
    end
    if second
        for l in eachindex(vout)
            vout[l] = y[n + l] + hi * yout[n + l]
        end
    end
    return xout
end

evaluate!(yout, ig::ShampineGordonIntegrator{T,F,false}, t) where {T,F} = evaluate!(yout, nothing, ig, t)

state_length(ig::ShampineGordonIntegrator) = ig.n
function store_state!(positions, velocities, column, ig::ShampineGordonIntegrator)
    n = ig.n
    positions[:, column] .= view(ig.y, 1:n)
    velocities === nothing || (velocities[:, column] .= view(ig.y, n+1:2n))
    return
end
statistics(ig::ShampineGordonIntegrator) = (; evaluations=ig.evaluations, steps=ig.steps,
                                            rejected=ig.rejected, order=ig.kold)
