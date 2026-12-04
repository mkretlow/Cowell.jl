using Cowell, LinearAlgebra

include(joinpath(@__DIR__, "common", "kepler_stm.jl"))

initial_state = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
augmented_state = vcat(initial_state, vec(Matrix{Float64}(I, 6, 6)))
epochs = [0.0, 0.2, 0.55, 1.0]
# Step control on the six state components; the STM follows the same steps.
result = propagate(kepler_stm!, augmented_state, epochs; control=1:6)
final_stm = reshape(result.states[7:42, end], 6, 6)
@show result.states[1:6, end] final_stm

offset = 1e-5
for component in eachindex(initial_state)
    plus, minus = copy(initial_state), copy(initial_state)
    plus[component] += offset
    minus[component] -= offset
    plus_final = propagate(kepler_stm!, plus, [first(epochs), last(epochs)]).states[:, end]
    minus_final = propagate(kepler_stm!, minus, [first(epochs), last(epochs)]).states[:, end]
    approximation = (plus_final - minus_final) / (2offset)
    println("STM column ", component, " finite-difference deviation ",
            norm(approximation - final_stm[:, component]))
end
