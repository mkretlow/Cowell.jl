@testset "Interpolated epochs" begin
    e = 0.9
    x0, v0 = perihelion_state(e)

    @testset "Accuracy and cost against stepping to every epoch" begin
        epochs = range(0, 4π, length=1001)
        dense = propagate(kepler!, x0, v0, epochs)
        stepped = propagate(kepler!, x0, v0, epochs; interpolate=false)
        @test dense.stats.evaluations < stepped.stats.evaluations / 2
        for (column, time) in enumerate(epochs)
            position, velocity = kepler_state(e, time)
            @test dense.positions[:, column] ≈ position atol=3e-13 rtol=0
            @test dense.velocities[:, column] ≈ velocity atol=5e-12 rtol=0
        end
    end

    @testset "Endpoint and repeated epochs" begin
        endpoint = propagate(kepler!, x0, v0, [0.0, 3.0])
        dense = propagate(kepler!, x0, v0, [0.0, 0.0, 0.7, 1.9, 3.0, 3.0])
        @test dense.positions[:, end] == dense.positions[:, end - 1] == endpoint.positions[:, end]
        @test dense.stats == endpoint.stats
        @test dense.positions[:, 1] == dense.positions[:, 2] == x0
    end

    @testset "Backward and first-order forms" begin
        epochs = [2.0, 1.4, 0.3, -0.5]
        position, velocity = kepler_state(e, 2.0)
        dense = propagate(kepler!, position, velocity, epochs)
        for (column, time) in enumerate(epochs)
            @test dense.positions[:, column] ≈ kepler_state(e, time)[1] atol=3e-13 rtol=0
        end
        oscillator!(dy, y, t) = (dy[1] = y[2]; dy[2] = -y[1])
        result = propagate(oscillator!, [1.0, 0.0], range(0, 10, length=101))
        @test result.states ≈ permutedims(hcat(cos.(result.times), -sin.(result.times))) atol=1e-13 rtol=0
    end

    @testset "evaluate! inside the last step" begin
        integrator = Integrator(kepler!, x0, v0, 0.0)
        step!(integrator)
        t1 = current_time(integrator)
        x, v = zeros(3), zeros(3)
        evaluate!(x, v, integrator, t1 / 3)
        position, velocity = kepler_state(e, t1 / 3)
        @test x ≈ position atol=1e-14
        @test v ≈ velocity atol=1e-12
        evaluate!(x, v, integrator, t1)
        @test x ≈ current_state(integrator)[2] atol=1e-15
        @test_throws DomainError evaluate!(x, v, integrator, 2t1)
    end
end
