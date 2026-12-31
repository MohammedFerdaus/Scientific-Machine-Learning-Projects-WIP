using Random
using LinearAlgebra
using Statistics
using CairoMakie

include(joinpath(@__DIR__, "mesh.jl"))
include(joinpath(@__DIR__, "solver.jl"))
include(joinpath(@__DIR__, "graph.jl"))
include(joinpath(@__DIR__, "model.jl"))
include(joinpath(@__DIR__, "train.jl"))

const EVALUATION_STEPS = 30

function rollout_errors(model, seed; domain_length, number_of_modes)
    problem = make_problem(seed; domain_length = domain_length)
    number_of_nodes = problem.graph.number_of_nodes
    initial = sample_initial_field(problem.mesh, MersenneTwister(seed + 7);
                                   number_of_modes = number_of_modes)

    cache = prepare_step(problem.system, problem.mesh.is_boundary, DEFAULT_TIME_STEP)
    exact = solve_trajectory(initial, cache, zeros(number_of_nodes), EVALUATION_STEPS)

    temperature = initial
    boundary_values = zeros(Float32, number_of_nodes)
    return map(1:EVALUATION_STEPS) do step
        temperature = predict_step(model, temperature, problem.graph, boundary_values)
        norm(temperature .- exact[:, step+1]) / norm(exact[:, step+1])
    end
end

error_table(model, seeds; settings...) =
    reduce(hcat, [rollout_errors(model, seed; settings...) for seed in seeds])

function report(label, errors)
    println(label)
    for step in (1, 10, 20, 30)
        row = errors[step, :]
        println("  step ", step, "  median ", round(median(row); digits = 3),
                "  best ", round(minimum(row); digits = 3),
                "  worst ", round(maximum(row); digits = 3))
    end
end

function main()
    model = load_model(joinpath(@__DIR__, "results", "model.jls"))

    small = error_table(model, 1001:1016; domain_length = 1.0, number_of_modes = 4)
    large = error_table(model, 2001:2016; domain_length = 2.0, number_of_modes = 8)

    report("training size, 16 problems", small)
    report("2x larger domain, 16 problems", large)

    figure = Figure(size = (800, 450))
    axis = Axis(figure[1, 1]; title = "Median rollout error over 16 unseen problems",
                xlabel = "step", ylabel = "relative error", yscale = log10)
    for (errors, label, colour) in ((small, "training size", :dodgerblue),
                                    (large, "2x larger domain", :orange))
        lower = [quantile(row, 0.25) for row in eachrow(errors)]
        upper = [quantile(row, 0.75) for row in eachrow(errors)]
        band!(axis, 1:EVALUATION_STEPS, lower, upper; color = (colour, 0.25))
        lines!(axis, 1:EVALUATION_STEPS, vec(median(errors; dims = 2)); color = colour, label = label)
    end
    axislegend(axis; position = :rb)

    mkpath(joinpath(@__DIR__, "figs"))
    save(joinpath(@__DIR__, "figs", "rollout_error_mean.png"), figure)
end

main()
