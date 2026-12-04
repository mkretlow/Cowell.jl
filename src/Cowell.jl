"""
    Cowell

Numerical integration of the equations of motion in Cartesian coordinates
(Cowell's method) for orbit propagation and determination. Second-order
equations `x″ = f(x, x′, t)` and first-order systems `y′ = f(y, t)`.

Integrators (methods): `Radau15()`, Everhart's 15th-order Gauss–Radau method
(the default), and `ShampineGordon()`, the variable-order Adams method of
Shampine & Gordon (1975). RADAU15's numerical core follows Everhart (1985). Step-size control and corrector termination
follow IAS15 (Rein & Spiegel 2015): one dimensionless criterion
`max|b₇| / max|a|`, lenient rejection, and corrector sweeps until the stage
forces settle. The roundoff floor of the step criterion accounts for force
noise and for its amplification near close encounters, so tight settings do
not make the step collapse.

Callbacks: `force!(acceleration, position, velocity, t)` and
`rhs!(derivative, state, t)`; they write every output component.

Main entry points: [`propagate`](@ref) for states at epochs, and
[`Integrator`](@ref) with [`step!`](@ref) and [`evaluate!`](@ref) for
step-by-step use with dense output. The method is an optional first argument
of both.
"""
module Cowell

export Integrator, step!, evaluate!, propagate, current_time, current_state
export IntegrationMethod, Radau15, ShampineGordon, AbstractIntegrator

# Methods and common interface

"""
    IntegrationMethod

Supertype of the integration methods: [`Radau15`](@ref), [`ShampineGordon`](@ref).
"""
abstract type IntegrationMethod end

"""
    Radau15()

Everhart's 15th-order Gauss–Radau method with IAS15-style step control (the
default). Keywords of [`Integrator`](@ref) and [`propagate`](@ref): `epsilon`,
`dt`, `adaptive`, `dtmax`, `maxiters`, `control`, `direction`.
"""
struct Radau15 <: IntegrationMethod end

"""
    ShampineGordon()

Variable-order (1–12), variable-step Adams PECE method of Shampine & Gordon
(1975), a port of their DE/STEP/INTRP code (netlib `ode`), on first-order
systems; second-order problems are integrated as `y = [x; x′]`. Two force
evaluations per step. Keywords: `rtol`, `atol` (scalars; error weights
`rtol·|yᵢ| + atol`), `dt` (initial step guess), `dtmax`, `control`, `direction`.
"""
struct ShampineGordon <: IntegrationMethod end

"""
    AbstractIntegrator

Supertype of the integrator states returned by [`Integrator`](@ref).
"""
abstract type AbstractIntegrator end

"""
    Integrator([method,] force!, x, v, t; kwargs...)    # x″ = force(x, x′, t)
    Integrator([method,] rhs!, y, t; kwargs...)         # y′ = rhs(y, t)

Integrator state at time `t` for `method` (default [`Radau15`](@ref)). Advance
it with [`step!`](@ref), read it with [`current_time`](@ref) and
[`current_state`](@ref), and evaluate the last step with [`evaluate!`](@ref).
The inputs are copied. The keywords depend on the method; see
[`Radau15`](@ref) and [`ShampineGordon`](@ref).
"""
Integrator(force!, x::AbstractVector, v::AbstractVector, t::Real; kwargs...) =
    Integrator(Radau15(), force!, x, v, t; kwargs...)
Integrator(rhs!, y::AbstractVector, t::Real; kwargs...) = Integrator(Radau15(), rhs!, y, t; kwargs...)
Integrator(::IntegrationMethod, ::AbstractVector, ::AbstractVector, ::Real; kwargs...) =
    throw(ArgumentError("the second argument must be the force or right-hand-side function"))

# Euclidean norm without a LinearAlgebra dependency.
euclidean(x) = sqrt(sum(abs2, x; init=zero(eltype(x))))

include("radau15.jl")
include("shampine_gordon.jl")
include("propagate.jl")

end
