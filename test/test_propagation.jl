@testset "Propagation" begin
    @testset "Harmonic oscillator" begin
        oscillator!(a, x, v, t) = (a[1] = -x[1])
        result = propagate(oscillator!, [1.0], [0.0], [0.0, 2π])
        @test result.positions[1, end] ≈ 1.0 atol=1e-14
        @test result.velocities[1, end] ≈ 0.0 atol=1e-14
        fixed = propagate(oscillator!, [1.0], [0.0], [0.0, 2π]; dt=0.05, adaptive=false)
        @test fixed.stats.steps == 126
        @test fixed.positions[1, end] ≈ 1.0 atol=1e-14
    end

    @testset "Kepler orbit e = $e" for e in (0.0, 0.5, 0.99)
        x0, v0 = perihelion_state(e)
        epochs = [0.0, 0.3, π, 5.0, 2π]
        result = propagate(kepler!, x0, v0, epochs; interpolate=false)
        position_tolerance = e < 0.9 ? 1e-13 : 1e-11
        for (column, time) in enumerate(epochs)
            position, velocity = kepler_state(e, time)
            @test result.positions[:, column] ≈ position atol=position_tolerance rtol=0
            # Near perihelion of e = 0.99 the acceleration is ~1e4: phase errors dominate.
            @test result.velocities[:, column] ≈ velocity rtol=(e < 0.9 ? 1e-12 : 1e-10)
        end
    end

    @testset "Inputs are not modified; static arrays work" begin
        x0, v0 = perihelion_state(0.5)
        copies = (copy(x0), copy(v0))
        result = propagate(kepler!, x0, v0, [0.0, 1.0])
        @test (x0, v0) == copies
        static = propagate(kepler!, MVector{3}(x0), SVector{3}(v0), [0.0, 1.0])
        @test static.positions == result.positions
    end

    @testset "Velocity- and time-dependent force, backward" begin
        start = 17.0
        force!(a, x, v, t) = (a[1] = v[1] + (t - start))
        epochs = start .+ [0.0, 0.125, 0.125, 0.82, 1.0]
        result = propagate(force!, [0.0], [1.0], epochs)
        elapsed = epochs .- start
        @test result.times == epochs
        @test vec(result.positions) ≈ 2expm1.(elapsed) .- elapsed .^ 2 ./ 2 .- elapsed atol=1e-14 rtol=0
        @test vec(result.velocities) ≈ 2exp.(elapsed) .- elapsed .- 1 atol=1e-14 rtol=0
        backward = propagate(force!, result.positions[:, end], result.velocities[:, end], reverse(epochs))
        @test backward.positions[:, end] ≈ [0.0] atol=1e-14
        @test backward.velocities[:, end] ≈ [1.0] atol=1e-14
    end

    @testset "Lagrange equilateral three-body solution" begin
        # Three equal masses on a rotating equilateral triangle; radius and
        # angular speed one in these units.
        phases = (0.0, 2π / 3, 4π / 3)
        x0 = collect(Iterators.flatten((cos(p), sin(p)) for p in phases))
        v0 = collect(Iterators.flatten((-sin(p), cos(p)) for p in phases))
        function gravity!(a, x, v, t)
            fill!(a, 0)
            for i in 1:2:5, j in i+2:2:5
                dx, dy = x[j] - x[i], x[j + 1] - x[i + 1]
                factor = sqrt(3) / (dx^2 + dy^2)^(3 // 2)
                a[i] += factor * dx; a[i + 1] += factor * dy
                a[j] -= factor * dx; a[j + 1] -= factor * dy
            end
            return nothing
        end
        result = propagate(gravity!, x0, v0, [0.0, 0.18, 0.93, 2.0, 2π])
        for (column, time) in enumerate(result.times), (body, phase) in enumerate(phases)
            rows = 2body-1:2body
            @test result.positions[rows, column] ≈ [cos(time + phase), sin(time + phase)] atol=1e-13
            @test result.velocities[rows, column] ≈ [-sin(time + phase), cos(time + phase)] atol=1e-13
        end
    end

    @testset "First-order system with variational equations" begin
        oscillator_stm!(dy, y, t) = for offset in 0:2:4
            dy[offset + 1] = y[offset + 2]
            dy[offset + 2] = -y[offset + 1]
        end
        y0 = [1.0, 0.0, 1.0, 0.0, 0.0, 1.0]
        for control in (nothing, 1:2)
            result = propagate(oscillator_stm!, y0, [0.0, 0.25, 1.2, 10.0]; control)
            for (column, t) in enumerate(result.times)
                @test result.states[:, column] ≈ [cos(t), -sin(t), cos(t), -sin(t), sin(t), cos(t)] atol=1e-13 rtol=0
            end
        end
    end

    @testset "Integrator, step! and current_state" begin
        x0, v0 = perihelion_state(0.5)
        integrator = Integrator(kepler!, x0, v0, 0.0)
        while current_time(integrator) < 2π
            step!(integrator; tstop=2π)
        end
        t, x, v = current_state(integrator)
        @test t == 2π
        @test x ≈ x0 atol=1e-13
        @test v ≈ v0 atol=1e-12
        @test integrator.steps > 10
        backward = Integrator(kepler!, x0, v0, 0.0; direction=-1)
        step!(backward)
        @test current_time(backward) < 0
        osc!(dy, y, t) = (dy[1] = y[2]; dy[2] = -y[1])
        first_order = Integrator(osc!, [1.0, 0.0], 0.0)
        step!(first_order; tstop=1.0)
        @test length(current_state(first_order)) == 2
    end

    @testset "Argument checks and failures" begin
        oscillator!(a, x, v, t) = (a[1] = -x[1])
        @test_throws ArgumentError propagate(oscillator!, [1.0], [0.0], [0.0, 1.0, 0.5])
        @test_throws ArgumentError propagate(oscillator!, [1.0], [0.0], Float64[])
        @test_throws ArgumentError propagate(oscillator!, [1.0], [0.0], [0.0, 1.0]; adaptive=false)
        @test_throws ArgumentError propagate(oscillator!, [1.0], [0.0], [0.0, 1.0]; control=[2])
        @test_throws DimensionMismatch propagate(oscillator!, [1.0], [0.0, 1.0], [0.0, 1.0])
        # Half an orbital period per fixed step does not converge.
        x0, v0 = perihelion_state(0.5)
        @test_throws ErrorException propagate(kepler!, x0, v0, [0.0, 2π]; dt=3.0, adaptive=false)
        @test_throws ErrorException propagate(kepler!, x0, v0, [0.0, 2π]; maxsteps=5)
        result = propagate(oscillator!, [1.0], [0.0], [3.0, 3.0])
        @test result.stats.steps == 0
        @test result.positions == [1.0 1.0]
    end
end
