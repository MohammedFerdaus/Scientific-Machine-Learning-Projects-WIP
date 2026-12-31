using Random
using LinearAlgebra
using Statistics
using CUDA
using CairoMakie

include(joinpath(@__DIR__, "mesh.jl"))
include(joinpath(@__DIR__, "solver.jl"))
include(joinpath(@__DIR__, "graph.jl"))
include(joinpath(@__DIR__, "model.jl"))
include(joinpath(@__DIR__, "train.jl"))

const NUMBER_OF_TRAINING_PROBLEMS = 64
const ROLLOUT_STEPS = 30
const FIGURE_FOLDER = joinpath(@__DIR__, "figs")
const RESULT_FOLDER = joinpath(@__DIR__, "results")

function check_gpu(model, problem)
    temperature = sample_initial_field(problem.mesh, MersenneTwister(5))
    boundary_values = zeros(Float32, problem.graph.number_of_nodes)
    on_cpu = predict_step(model, temperature, problem.graph, boundary_values)

    gpu_model, gpu_graph = cu(model), cu(problem.graph)
    gpu_temperature, gpu_boundary = cu(temperature), cu(boundary_values)
    on_gpu = predict_step(gpu_model, gpu_temperature, gpu_graph, gpu_boundary)
    @assert isapprox(Array(on_gpu), on_cpu; rtol = 1e-3) "GPU and CPU predictions disagree"

    Zygote.gradient(gpu_model) do network
        prediction = predict_step(network, gpu_temperature, gpu_graph, gpu_boundary)
        residual_loss(prediction, gpu_temperature, gpu_graph)
    end
    
    println("GPU check passed on ", CUDA.name(CUDA.device()))
end

function rollout(model, problem, initial_temperature, number_of_steps)
    number_of_nodes = problem.graph.number_of_nodes
    cache = prepare_step(problem.system, problem.mesh.is_boundary, DEFAULT_TIME_STEP)
    exact = solve_trajectory(initial_temperature, cache, zeros(number_of_nodes), number_of_steps)

    predicted = zeros(Float32, number_of_nodes, number_of_steps + 1)
    predicted[:, 1] = initial_temperature
    for step in 1:number_of_steps
        predicted[:, step+1] = predict_step(model, predicted[:, step], problem.graph,
                                            zeros(Float32, number_of_nodes))
    end
    
    return exact, predicted
end

relative_errors(exact, predicted) =
    [norm(predicted[:, step] .- exact[:, step]) / norm(exact[:, step]) for step in 2:size(exact, 2)]

function mean_step_error(model, problems)
    generator = MersenneTwister(123)
    return mean(problems) do problem
        initial = sample_initial_field(problem.mesh, generator)
        exact, predicted = rollout(model, problem, initial, 1)
        norm(predicted[:, 2] .- exact[:, 2]) / norm(exact[:, 2] .- exact[:, 1])
    end
end

function plot_loss(loss_history)
    figure = Figure(size = (800, 450))
    axis = Axis(figure[1, 1]; title = "Physics residual loss", xlabel = "iteration",
                ylabel = "loss", yscale = log10)
    lines!(axis, 1:length(loss_history), loss_history)
    save(joinpath(FIGURE_FOLDER, "loss.png"), figure)
end

function plot_material(problem)
    number_of_triangles = size(problem.mesh.triangles, 2)
    corners = permutedims(problem.mesh.positions[:, vec(problem.mesh.triangles)])
    faces = permutedims(reshape(collect(1:3*number_of_triangles), 3, number_of_triangles))

    figure = Figure(size = (900, 400))
    for (column, values, title) in ((1, problem.conductivity, "Conductivity"),
                                    (3, problem.source, "Heat source"))
        axis = Axis(figure[1, column]; title = title, aspect = DataAspect())
        drawn = mesh!(axis, corners, faces; color = repeat(values; inner = 3), shading = NoShading)
        Colorbar(figure[1, column+1], drawn)
    end
    save(joinpath(FIGURE_FOLDER, "material.png"), figure)
end

function draw_field!(position, mesh, values, title, colormap, limits)
    axis = Axis(position; title = title, aspect = DataAspect())
    return mesh!(axis, permutedims(mesh.positions), permutedims(mesh.triangles);
                 color = values, colormap = colormap, colorrange = limits, shading = NoShading)
end

function plot_fields(problem, exact, predicted, file_name)
    figure = Figure(size = (1200, 950))
    number_of_steps = size(exact, 2) - 1

    for (row, step) in enumerate((1, number_of_steps ÷ 3, number_of_steps))
        truth = exact[:, step+1]
        guess = predicted[:, step+1]
        difference = abs.(guess .- truth)
        limits = extrema(truth)

        solver_plot = draw_field!(figure[row, 1], problem.mesh, truth, "Solver, step $step", :inferno, limits)
        draw_field!(figure[row, 2], problem.mesh, guess, "PI-GNN, step $step", :inferno, limits)
        Colorbar(figure[row, 3], solver_plot)
        error_plot = draw_field!(figure[row, 4], problem.mesh, difference, "Absolute error", :viridis,
                                 (0, maximum(difference) + 1e-8))
        Colorbar(figure[row, 5], error_plot)
    end
    save(joinpath(FIGURE_FOLDER, file_name), figure)
end

function plot_rollout_error(small_errors, large_errors)
    figure = Figure(size = (800, 450))
    axis = Axis(figure[1, 1]; title = "Rollout error against the solver", xlabel = "step",
                ylabel = "relative error", yscale = log10)
    lines!(axis, 1:length(small_errors), small_errors; label = "training size")
    lines!(axis, 1:length(large_errors), large_errors; label = "2x larger domain")
    axislegend(axis; position = :rb)
    save(joinpath(FIGURE_FOLDER, "rollout_error.png"), figure)
end

function evaluate_problem(model, problem, file_name)
    initial = sample_initial_field(problem.mesh, MersenneTwister(7))
    exact, predicted = rollout(model, problem, initial, ROLLOUT_STEPS)
    plot_fields(problem, exact, predicted, file_name)
    return relative_errors(exact, predicted)
end

function main()
    @assert CUDA.functional() "No NVIDIA GPU found"
    CUDA.allowscalar(false)
    mkpath(FIGURE_FOLDER)
    mkpath(RESULT_FOLDER)

    generator = MersenneTwister(1)
    training_problems = make_problems(NUMBER_OF_TRAINING_PROBLEMS, generator)
    unseen_problems = [make_problem(seed) for seed in 1001:1016]

    untrained_model = init_model(generator)
    check_gpu(untrained_model, training_problems[1])
    println("untrained one step error: ", mean_step_error(untrained_model, unseen_problems))

    model, loss_history = train_model(untrained_model, training_problems, generator;
        device = cu, checkpoint_path = joinpath(RESULT_FOLDER, "checkpoint.jls"))
    save_model(joinpath(RESULT_FOLDER, "model.jls"), model)
    save_model(joinpath(RESULT_FOLDER, "loss_history.jls"), loss_history)
    println("trained one step error: ", mean_step_error(model, unseen_problems))

    plot_loss(loss_history)
    plot_material(unseen_problems[1])
    small_errors = evaluate_problem(model, unseen_problems[1], "fields.png")
    large_errors = evaluate_problem(model, make_problem(2001; domain_length = 2.0), "fields_large.png")
    plot_rollout_error(small_errors, large_errors)
    println("Figures saved in ", FIGURE_FOLDER)
end

main()
