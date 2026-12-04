using Cowell

# Fixed steps: harmonic oscillator over one period with dt = 0.05.
oscillator!(acceleration, position, velocity, time) = (acceleration[1] = -position[1])
energy(x, v) = (v[1]^2 + x[1]^2) / 2

result = propagate(oscillator!, [1.0], [0.0], [0.0, 2π]; dt=0.05, adaptive=false)
initial_energy = energy(result.positions[:, 1], result.velocities[:, 1])
final_energy = energy(result.positions[:, end], result.velocities[:, end])
println("Steps:          $(result.stats.steps)")
println("Initial energy: $initial_energy")
println("Final energy:   $final_energy")
println("Energy error:   $(abs(final_energy - initial_energy))")
