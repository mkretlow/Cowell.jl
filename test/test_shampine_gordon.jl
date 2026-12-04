@testset "Methods and Shampine–Gordon" begin
    @testset "Method argument" begin
        x0, v0 = perihelion_state(0.5)
        default = propagate(kepler!, x0, v0, [0.0, 1.0, 2.0])
        explicit = propagate(Radau15(), kepler!, x0, v0, [0.0, 1.0, 2.0])
        @test explicit.positions == default.positions
        @test explicit.stats == default.stats
        @test Integrator(Radau15(), kepler!, x0, v0, 0.0) isa AbstractIntegrator
        @test Integrator(ShampineGordon(), kepler!, x0, v0, 0.0) isa AbstractIntegrator
        # Keywords belong to their method.
        @test_throws MethodError propagate(ShampineGordon(), kepler!, x0, v0, [0.0, 1.0]; epsilon=1e-9)
        @test_throws MethodError propagate(Radau15(), kepler!, x0, v0, [0.0, 1.0]; rtol=1e-9)
        @test_throws ArgumentError propagate(Radau15(), x0, v0, [0.0, 1.0])
    end

    @testset "Bitwise agreement with the Fortran DE/STEP of SSD/SSO" begin
        # ode_adams_mk_yyp.f90 compiled with gfortran, DE called once with
        # iflag = −1 to tout = 2π for the Kepler problem as a first-order system,
        # with r³ computed as r²·sqrt(r²) on both sides.
        function rhs!(yp, y, t)
            r2 = y[1] * y[1] + y[2] * y[2] + y[3] * y[3]
            r3 = r2 * sqrt(r2)
            yp[1:3] .= y[4:6]
            yp[4:6] .= -y[1:3] ./ r3
        end
        references = (
            (0.9, 1e-10, 656, [9.99999999243353921e-02, -3.29338692663040718e-08, 0.0,
                               7.53264540853598685e-07, 4.35889894503023800e+00, 0.0]),
            (0.99, 1e-12, 1470, [9.99999999987477226e-03, -1.35112580336945960e-09, 0.0,
                                 9.57719791526511086e-07, 1.41067359797379090e+01, 0.0]))
        for (e, tolerance, evaluations, state) in references
            y0 = [1 - e, 0, 0, 0, sqrt((1 + e) / (1 - e)), 0]
            result = propagate(ShampineGordon(), rhs!, y0, [0.0, 2π]; rtol=tolerance, atol=tolerance)
            @test result.stats.evaluations == evaluations
            @test result.states[:, end] == state
        end
    end

    @testset "Kepler orbit e = $e" for e in (0.5, 0.9)
        x0, v0 = perihelion_state(e)
        epochs = [0.0, 0.3, π, 5.0, 2π]
        result = propagate(ShampineGordon(), kepler!, x0, v0, epochs; rtol=1e-14, atol=1e-14)
        for (column, time) in enumerate(epochs)
            position, velocity = kepler_state(e, time)
            @test result.positions[:, column] ≈ position atol=1e-10 rtol=0
            @test result.velocities[:, column] ≈ velocity atol=1e-9 rtol=0
        end
        # Interpolated epochs are as accurate as stepping to every epoch.
        stepped = propagate(ShampineGordon(), kepler!, x0, v0, epochs; rtol=1e-14, atol=1e-14, interpolate=false)
        @test stepped.positions ≈ result.positions atol=1e-10 rtol=0
    end

    @testset "Backward integration and first-order systems" begin
        x0, v0 = perihelion_state(0.5)
        position, velocity = kepler_state(0.5, 2.0)
        backward = propagate(ShampineGordon(), kepler!, position, velocity, [2.0, 1.0, 0.0];
                             rtol=1e-14, atol=1e-14)
        @test backward.positions[:, end] ≈ x0 atol=1e-10
        @test backward.positions[:, 2] ≈ kepler_state(0.5, 1.0)[1] atol=1e-10
        oscillator!(dy, y, t) = (dy[1] = y[2]; dy[2] = -y[1])
        result = propagate(ShampineGordon(), oscillator!, [1.0, 0.0], range(0, 10, length=51);
                           rtol=1e-13, atol=1e-13)
        @test result.states ≈ permutedims(hcat(cos.(result.times), -sin.(result.times))) atol=1e-10 rtol=0
        @test result.stats.order > 6
    end

    @testset "Integrator, step!, evaluate!" begin
        x0, v0 = perihelion_state(0.5)
        integrator = Integrator(ShampineGordon(), kepler!, x0, v0, 0.0; rtol=1e-13, atol=1e-13)
        while current_time(integrator) < 3.0
            step!(integrator; tstop=3.0)
        end
        t, x, v = current_state(integrator)
        @test t == 3.0
        @test x ≈ kepler_state(0.5, 3.0)[1] atol=1e-10
        x_mid, v_mid = zeros(3), zeros(3)
        t_mid = t - integrator.hold / 2
        evaluate!(x_mid, v_mid, integrator, t_mid)
        @test x_mid ≈ kepler_state(0.5, t_mid)[1] atol=1e-10
        @test_throws DomainError evaluate!(x_mid, v_mid, integrator, t + 1)
        free = Integrator(ShampineGordon(), kepler!, x0, v0, 0.0; direction=-1)
        step!(free)
        @test current_time(free) < 0
    end

    @testset "Step control on the state only" begin
        include(joinpath(@__DIR__, "..", "examples", "common", "kepler_stm.jl"))
        x0, v0 = perihelion_state(0.5)
        y0 = [x0; v0; vec(Matrix(1.0I, 6, 6))]
        all_components = propagate(ShampineGordon(), kepler_stm!, y0, [0.0, 2π])
        state_only = propagate(ShampineGordon(), kepler_stm!, y0, [0.0, 2π]; control=1:6)
        @test state_only.stats.evaluations <= all_components.stats.evaluations
        @test state_only.states[1:6, end] ≈ [x0; v0] atol=1e-7
    end

    @testset "Failures" begin
        x0, v0 = perihelion_state(0.5)
        # Below the working precision, DE's crash test asks for larger tolerances.
        @test_throws ErrorException propagate(ShampineGordon(), kepler!, x0, v0, [0.0, 1.0]; rtol=1e-17, atol=1e-17)
        @test_throws ArgumentError propagate(ShampineGordon(), kepler!, x0, v0, [0.0, 1.0]; rtol=0, atol=0)
        @test_throws ErrorException propagate(ShampineGordon(), kepler!, x0, v0, [0.0, 2π]; maxsteps=5)
    end

    @testset "BigFloat" begin
        setprecision(128) do
            e = big"0.5"
            x0, v0 = [1 - e, 0, 0], [0, sqrt((1 + e) / (1 - e)), 0]
            result = propagate(ShampineGordon(), kepler!, x0, v0, [big(0), 2big(π)])
            @test eltype(result.positions) == BigFloat
            @test Float64(maximum(abs, result.positions[:, end] - x0)) < 1e-25
        end
    end
end
