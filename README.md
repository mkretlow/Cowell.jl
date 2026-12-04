# Cowell.jl

Dependency-free numerical integration of the equations of motion in Cartesian
coordinates — Cowell's method — for orbit propagation: perturbed ephemerides,
close approaches, and the variational equations used in differential orbit
correction. The integrator is Edgar Everhart's 15th-order Gauss–Radau method
(RADAU15) with step-size control after IAS15 (Rein & Spiegel 2015). The caller supplies the
force model, units and time scale. For very long dynamical integrations, use a
symplectic method suited to the problem.

## Install from a local checkout

Run Julia 1.10 or later with `julia --project=.` in this directory, or add the
checkout to another environment with `Pkg.develop(path="/path/to/Cowell.jl")`.

## Propagate an orbit

```julia
using Cowell, LinearAlgebra

function kepler!(acceleration, position, velocity, time)
    radius_squared = dot(position, position)
    acceleration .= -position ./ (radius_squared * sqrt(radius_squared))
    return nothing
end

# The initial state is at the first epoch; output columns follow the epochs.
result = propagate(kepler!, [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.75, 2.0, 2π])
result.positions[:, 2]
result.stats        # (evaluations, steps, rejected, stalls)
```

`propagate` returns `(times, positions, velocities, stats)` and does not modify
its inputs. Epochs may be descending for backward integration; repeated epochs
return repeated states. By default the steps end only at the last epoch and the
other epochs are evaluated from the step polynomials, which is much cheaper for
many closely spaced epochs (observation times) and as accurate at the default
settings. `interpolate=false` ends a step at every epoch instead.

For first-order systems use `propagate(rhs!, state, epochs; kwargs...)` with
`rhs!(derivative, state, time)`; it returns `(times, states, stats)`. A
differential correction program can append the state-transition matrix to the
state, integrate `Φ′ = (∂rhs/∂state) Φ` alongside it, and pass `control=1:6`
so that step control uses the physical state only.

Both callbacks take the output array first and must write every component on
every call. Model parameters belong in a closure. The state arguments are
scratch vectors: treat them as read-only. Callbacks may be called again at
earlier times when a step is retried.

## Step by step

```julia
integrator = Integrator(kepler!, [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], 0.0)
step!(integrator)                      # one adaptive step
step!(integrator; tstop=1.0)           # a step that ends at t = 1 if it gets there
t, x, v = current_state(integrator)
x_mid, v_mid = zeros(3), zeros(3)
evaluate!(x_mid, v_mid, integrator, t - 0.01)   # dense output inside the last step
```

Without `tstop`, steps go in the direction given by `direction=±1`.

## Integrators and when to use them

The method is an optional first argument of `propagate` and `Integrator`;
RADAU15 is the default, so every call above uses it:

```julia
x0, v0, epochs = [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 1.0, 2π]
propagate(kepler!, x0, v0, epochs)                                   # Radau15()
propagate(ShampineGordon(), kepler!, x0, v0, epochs; rtol=1e-13, atol=1e-13)
integrator = Integrator(ShampineGordon(), kepler!, x0, v0, 0.0)
```

Keywords belong to their method (`epsilon` for RADAU15, `rtol`/`atol` for
Shampine–Gordon); passing another method's keyword is an error.

| Method | Status | Force evaluations per step | Order and steps | Notes |
|---|---|---|---|---|
| `Radau15()` | available | ≈ 15 (2 corrector sweeps), large steps | 15, variable step | self-starting; robust at close encounters, discontinuities and noisy forces |
| `ShampineGordon()` | available | 2 (Adams PECE) | variable order (1–12), variable step | port of the Shampine–Gordon DE/STEP/INTRP code used in the Fortran SSD/SSO programs, bitwise identical results; second-order problems as `y = [x; x′]` |
| `StormerCowell()` | planned (for satellites, with Sputnik.jl) | 1 (double integration) | fixed order (≤ 9 back points), variable step | Berry (2004); with constant steps it reduces to the classical Störmer–Cowell method |
| `GaussJackson()` | planned (for satellites, with Sputnik.jl) | 1 | fixed order 8, fixed step | summed Störmer–Cowell; standard of US space surveillance |

Measured on Kepler orbits, 10 revolutions (position error at the return to
perihelion; Julia 1.13.2, 2026-12-04):

| e | RADAU15: ε → evaluations / error | Shampine–Gordon: tolerance → evaluations / error |
|---|---|---|
| 0.5 | 1e-3 → 6 019 / 7e-10; 1e-4 → 7 186 / 2e-13; default 1e-9 → 18 021 / 9e-15 | 1e-10 → 3 198 / 3e-7; 1e-12 → 4 395 / 4e-9; 1e-15 → 8 797 / 7e-12 |
| 0.9 | 1e-3 → 9 774 / 1e-7; 1e-4 → 12 517 / 2e-11; default → 35 451 / 1e-12 | 1e-10 → 6 151 / 6e-6; 1e-12 → 8 512 / 9e-8; 1e-14 → 12 547 / 2e-10 |
| 0.99 | 1e-4 → 20 044 / 3e-10; 1e-5 → 23 895 / 4e-11; default → 57 981 / 3e-11 | 1e-10 → 9 998 / 3e-5; 1e-12 → 13 934 / 2e-6; 3e-15 → 23 112 / 6e-9 |

Overhead per evaluation with this cheap force: 150 ns (RADAU15), 220 ns
(Shampine–Gordon). Shampine–Gordon cannot go below a tolerance of about 3e-15 in
`Float64` (its crash test asks for larger tolerances).

With realistic force models (`work/benchmarks/`, 101 output epochs, error =
largest position difference against a RADAU15 run at ε = 1e-12, checked
against Shampine–Gordon at 3e-15; Sun + 8 planets from VSOP87 at ≈ 0.9 ms per
evaluation, so run time ∝ evaluations):

| Case | Moderate accuracy: evaluations (error) | High accuracy: evaluations (error) |
|---|---|---|
| Main-belt asteroid, e = 0.15, 20 years | RADAU15 7 824 (4e-8 au) · Shampine–Gordon 5 255 (4e-8 au) | RADAU15 8 998 (6e-11 au) · Shampine–Gordon 8 217 (1e-9 au, its best) |
| Near-Earth asteroid, e = 0.6, 20 years | RADAU15 10 811 (2e-8 au) · Shampine–Gordon 5 938 (5e-8 au) | RADAU15 12 137 (6e-12 au) · Shampine–Gordon 8 923 (6e-10 au) |
| Earth approach to 0.005 au, 2 years | RADAU15 1 635 (6e-8 au) · Shampine–Gordon 951 (8e-9 au) | RADAU15 1 905 (1e-11 au) · Shampine–Gordon 1 470 (6e-11 au) |
| LEO, 500 km, J2–J6 + drag, 2 days | RADAU15 8 494 (1 mm, its cheapest) · Shampine–Gordon 4 731 (13 cm) | RADAU15 9 722 (0.05 mm) · Shampine–Gordon 12 609 (0.16 mm) |

Which method suits which application (from these measurements and Berry 2004):

- **Cost is set by the force evaluations, and the accuracy target decides.**
  Shampine–Gordon needs 1.3–2 times fewer evaluations than RADAU15 at moderate
  accuracy (relative errors around 1e-8–1e-9 of the orbit size); below about
  1e-10 RADAU15 is as cheap or cheaper, and only RADAU15 reaches 1e-11–1e-15.
  RADAU15 cannot be made much cheaper than its loosest settings: on the LEO
  case it already gives 1 mm with its fewest evaluations, so lower accuracy
  targets (decimetres to metres) favour the multistep methods. None of the
  methods is more accurate in principle; they differ in cost per accuracy and
  in robustness.
- **Close encounters, manoeuvres, eclipse transitions, force noise:** RADAU15.
  It starts without a history, so discontinuities only require stopping at the
  event time, and its step control copes with roundoff amplification near
  encounters. Multistep methods must restart at every discontinuity.
- **Earth satellites:** at the metre-level accuracy of space surveillance the
  multistep methods are cheaper (Shampine–Gordon 4 731 evaluations for 13 cm
  against RADAU15's minimum of 8 494 in the LEO case); methods with one
  evaluation per step should halve that again. Berry 2004 (tests with drag): fixed-step Gauss–Jackson
  for near-circular orbits (e < 0.15); variable-step Störmer–Cowell or a Sundman
  time transformation above e ≈ 0.15 (about 15 % faster than fixed-step
  Gauss–Jackson in his orbit determination runs); Shampine–Gordon becomes better than fixed steps only above e ≈ 0.6,
  because it needs two evaluations per step and prefers constant steps.
- **Asteroids and comets (orbit determination, ephemerides):** RADAU15 for
  high accuracy, arcs with planetary close approaches and high eccentricity;
  Shampine–Gordon for long, smooth arcs at moderate accuracy, e.g. many quick
  propagations, and for comparisons with the Fortran SSD/SSO programs.
- **Reference solutions and roundoff studies:** RADAU15 with an extended-precision
  type (see below).
- **Many output epochs** (observation times, conjunction screening): all methods
  provide interpolation; use `interpolate=true` (the default).

## Accuracy and step control (RADAU15)

- `epsilon` (default `1e-9` for `Float64`) limits the last series coefficient
  `b₇` relative to the largest force, `max|b₇| / max|a|` over the controlled components (IAS15). The
  criterion is dimensionless and needs no absolute tolerances; components that
  cross zero do not affect it. It is conservative: in Kepler tests
  (`e` = 0.5–0.99) the `Float64` error is at its roundoff floor for
  `epsilon ≤ 1e-6`. It does not bound the global error; compare solutions with
  different settings or higher precision to check a propagation.
- A trial step is repeated only when the proposed step is below a quarter of
  it; steps grow by at most a factor of four. `dt` sets the initial step
  (estimated if omitted), `dtmax` the largest step, and `adaptive=false, dt=…`
  gives fixed steps, shortened at the last epoch.
- `b₇` cannot be resolved below its roundoff noise, which is the force
  roundoff times the gain of the seventh divided difference (≈ 1.15e4), and
  near close encounters is amplified by the force gradient (∝ |x|/r). The step
  criterion never asks for less than twice this noise, so tight settings do not
  make the step collapse at encounters; below that level `epsilon` has no
  further effect.
- Noise that the corrector cannot see also limits `b₇`: an ephemeris
  evaluated at absolute Julian dates (≈ 2.46e6, resolution 4.7e-10 d) gives
  every stage force a fixed jitter, the same in every sweep. Near a close
  approach this kept `|b₇|` at a constant level and would shrink the step to
  the time resolution. The step therefore never falls below 1/50 of the step
  from the force time scale `τ = sqrt(2|a|²/(|ȧ|² + |a|·|ä|))` of Pham, Rein &
  Spiegel (2024), computed from `b₁` and `b₂` (which amplify noise about 100
  times less). In normal operation the `b₇` step is 0.13–1 times that step.
  Passing times relative to a nearby reference epoch to the ephemeris avoids
  the noise in the first place.
- The corrector iterates until the stage forces settle to 16 eps. Force models
  with noise (interpolated ephemerides, long sums of perturbations) cannot
  settle that far: when a sweep improves the forces by less than a fifth and
  the noise is at most `sqrt(eps)`, the step is accepted and counted in
  `stats.stalls`. Otherwise the step is halved, or an error is raised in
  fixed-step mode. `maxiters` limits sweeps per trial step, `maxsteps` the
  steps of `propagate`.
- Use `Float64` for standard propagation; see below for other types. Time is
  kept with a compensated low-order part; set epochs relative to a nearby
  reference epoch when you need finer resolution than an absolute Julian date
  can represent.

## Accuracy control (Shampine–Gordon)

`rtol` and `atol` (default `1e-12` for `Float64`, the same multiple of `eps` for
other types) set the error weights `rtol·|yᵢ| + atol`; the local error per unit
step is kept below `max(rtol, atol)` in that weighted norm, as in the Fortran.
Components outside `control` get no weight. The global error is much larger
than the tolerance (see the table above), so set tolerances from a test
against tighter settings or RADAU15. When the tolerances are too small for the
working precision, the integrator stops with an error that names the smallest
usable values (DE's `iflag = 3`). A warning reports apparent stiffness (order
≤ 4 for 50 steps). Without `tstop`, the first step is estimated from the
state's time scale; `dt` gives an initial guess and `dtmax` an upper limit.

## Extended precision

The code is generic in the floating-point type: give the initial state, the
epochs and the constants of the force model the same type, and write the force
model without `Float64` literals in its arithmetic. The Gauss–Radau spacings
are computed at the working precision, and the default `epsilon` scales with
the type as `1e-9 · (eps(T)/eps(Float64))^(2/5)` (1e-9 for `Float64`, ≈ 5e-16 for
double-double types, ≈ 6e-17 for 113-bit types), so that every type reaches its
roundoff level with the same margin.

```julia
using Cowell, DoubleFloats
x0, v0 = Double64[1, 0, 0], Double64[0, 1, 0]
result = propagate(kepler!, x0, v0, [0, 2Double64(π)])   # kepler! as above
```

Note `2Double64(π)`: `Double64[0, 2π]` would convert the `Float64` value of 2π and
end the orbit 2e-16 short of a full revolution.

Measured on one revolution of an `e = 0.5` Kepler orbit (Julia 1.13.2,
x86-64 Linux, 2026-12-04). "Loosest ε" is the largest `epsilon` that still
reaches the type's roundoff level; the error then scales roughly like
`epsilon^(16/7)`, and that level is reached near `epsilon ≈ eps(T)^0.4`.

| Type (package) | Digits | Default ε: evaluations / error / time | Loosest ε: value / evaluations / time | Cost per evaluation |
|---|---|---|---|---|
| `Float32` | 7 | 312 / 4e-6 / < Float64 | 1e-3 / 312 | < 1 × |
| `Float64` | 16 | 1 851 / 4e-15 / 1 × | 1e-6 / 1 041 / 0.6 × | 1 × |
| `Double64` (DoubleFloats.jl) | 32 | 20 744 / 1e-32 / 170 × | 1e-12 / 9 402 / 79 × | 14 × |
| `Float64x2` (MultiFloats.jl) | 32 | 20 744 / 3e-31 / 130 × | 1e-12 / 9 402 / 57 × | 11 × |
| `Float128` (Quadmath.jl) | 34 | 28 451 / 2e-33 / 580 × | 1e-14 / 18 073 / 370 × | 36 × |
| `BigFloat`, 113 bit | 34 | 28 451 / 2e-33 / 3 100 × | 1e-14 / 18 073 / 1 900 × | 180 × |
| `Float64x4` (MultiFloats.jl) | 64 | — | 1e-24 / 600 023 (error 1e-59) | 97 × |

- Double-double types (`Double64`, `Float64x2`) are the cheapest way to about
  32 digits: 60–170 times the `Float64` run time for 16 more digits.
  `Float64x2` is slightly faster, `Double64` slightly more accurate.
- `Float128` (software quad precision) costs 2–4 times more than double-double
  for two more digits. `BigFloat` allocates on every operation and is 5–6 times
  slower than `Float128` at the same precision; use it only for reference
  solutions or precisions beyond the fixed-width types.
- The defaults keep a margin for harder force models than this Kepler orbit;
  check with a looser `epsilon` whether a problem needs it.
- Extended precision helps only if the force model is computed at that
  precision: planetary ephemerides or tabulated data in `Float64` limit the
  result to `Float64` accuracy. Its uses are reference solutions, separating
  roundoff from truncation error, and long or chaotic integrations.
- These packages are not dependencies of Cowell.jl; add the one you need to
  your own environment.

## Examples

The following applications use self-contained force and observation models.
Each script runs without external data or packages.

- [Jupiter gravity assist](examples/jupiter_flyby.jl) starts at three Jovian
  equatorial radii and propagates six days in each direction in the circular
  restricted Sun–Jupiter problem. It reports the velocity turn, the change in
  heliocentric orbital energy, and the drift in the Jacobi constant.
  [JPL planetary parameters](https://ssd.jpl.nasa.gov/planets/phys_par.html)
- [Satellite nodal precession](examples/satellite_nodal_precession.jl) propagates
  a retrograde low Earth orbiter with and without Earth's oblateness. It
  compares the measured node drift with the first-order secular rate.
  [NASA orbit primer](https://science.nasa.gov/wp-content/uploads/2023/05/GDC_OrbitPrimer.pdf#page=4)
- [Optical asteroid orbit fit](examples/optical_orbit_fit.jl) uses a state
  transition matrix to correct a six-component initial state from 18 noisy
  synthetic directions, then checks the predicted direction at a later epoch.

Run one with `julia --project=. examples/jupiter_flyby.jl`.

The shorter examples cover individual features.

- Harmonic oscillator and circular two-body solution ([example01.jl](examples/example01.jl)).
- Restricted star–planet–test-particle ephemeris ([example02.jl](examples/example02.jl)).
- Eccentric Kepler orbit through perihelion ([example03.jl](examples/example03.jl)).
- Two-body variational equations and finite-difference comparison ([example04.jl](examples/example04.jl)).
- Fixed-step oscillator ([example05.jl](examples/example05.jl)).

Run the test suite with `julia --project=. -e 'using Pkg; Pkg.test()'`. The tests
compare with analytic Kepler orbits (`e` up to 0.99), the Lagrange three-body
solution, velocity- and time-dependent forces with a closed-form solution, and
first-order variational equations; they check interpolated epochs, force noise,
close encounters in the Pythagorean three-body problem, and 15th-order
convergence in `BigFloat`.

## References

Everhart, E. (1985). An efficient integrator that uses Gauss–Radau spacings.
In *Dynamics of Comets: Their Origin and Evolution*, pp. 185–202.
[doi:10.1017/S0252921100083913](https://doi.org/10.1017/S0252921100083913).

Berry, M. M. (2004). *A variable-step double-integration multi-step integrator.*
PhD dissertation, Virginia Polytechnic Institute and State University.
[hdl:10919/11155](http://hdl.handle.net/10919/11155).

Shampine, L. F., & Gordon, M. K. (1975). *Computer Solution of Ordinary
Differential Equations: The Initial Value Problem.* W. H. Freeman. Fortran
code `ode` (DE/STEP/INTRP) on netlib.

Pham, D., Rein, H., & Spiegel, D. S. (2024). A new timestep criterion for
N-body simulations. *The Open Journal of Astrophysics* 7.
[arXiv:2401.02849](https://arxiv.org/abs/2401.02849).

Rein, H., & Spiegel, D. S. (2015). IAS15: a fast, adaptive, high-order
integrator for gravitational dynamics, accurate to machine precision over a
billion orbits. *MNRAS* 446, 1424–1437.
[doi:10.1093/mnras/stu2164](https://doi.org/10.1093/mnras/stu2164).
