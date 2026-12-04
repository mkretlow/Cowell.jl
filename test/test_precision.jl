@testset "Precision" begin
    @testset "Gauss–Radau spacings" begin
        @test Cowell.radau_spacings(Float64) ≈ collect(Cowell.SPACINGS) rtol=0 atol=2eps()
        @test Cowell.radau_spacings(Float32) == Float32.(Cowell.radau_spacings(Float64))
        setprecision(256) do
            for h in Cowell.radau_spacings(BigFloat)
                z = 2h - 1
                previous, polynomial = one(z), z
                for n in 2:8
                    previous, polynomial = polynomial, ((2n - 1) * z * polynomial - (n - 1) * previous) / n
                end
                @test abs(polynomial + previous) < big"1e-70"
            end
        end
    end

    @testset "Fifteenth order in BigFloat" begin
        setprecision(192) do
            rate!(dy, y, t) = (dy[1] = y[1])
            errors = map((2, 4, 8)) do steps
                result = propagate(rate!, BigFloat[1], [big(0), big(1)]; dt=inv(big(steps)),
                                   adaptive=false, maxiters=128)
                abs(result.states[1, end] - exp(big(1)))
            end
            @test all(14.5 .< log2.(errors[1:2] ./ errors[2:3]) .< 15.5)
            @test last(errors) < big"1e-29"
        end
    end

    @testset "Default epsilon scales with the precision" begin
        @test Cowell.default_epsilon(Float64) == 1e-9
        @test 1e-6 < Cowell.default_epsilon(Float32) < 1e-5
        setprecision(128) do
            e = big"0.5"
            x_wide, v_wide = [1 - e, 0, 0], [0, sqrt((1 + e) / (1 - e)), 0]
            wide = propagate(kepler!, x_wide, v_wide, [big(0), 2big(π)])
            @test Float64(maximum(abs, wide.positions[:, end] - x_wide)) < 1e-35
        end
    end

    @testset "Float32 and BigFloat Kepler orbits" begin
        x0, v0 = perihelion_state(0.5)
        single = propagate(kepler!, Float32.(x0), Float32.(v0), Float32[0, 2π]; epsilon=1f-5)
        @test eltype(single.positions) == Float32
        @test single.positions[:, end] ≈ Float32.(x0) atol=1f-5
        setprecision(128) do
            e = big"0.5"
            x_wide, v_wide = [1 - e, 0, 0], [0, sqrt((1 + e) / (1 - e)), 0]
            wide = propagate(kepler!, x_wide, v_wide, [big(0), 2big(π)]; epsilon=big"1e-22")
            @test Float64(maximum(abs, wide.positions[:, end] - x_wide)) < 1e-25
        end
    end
end
