using Random
using LinearAlgebra
using Statistics
using CUDA
using Adapt
using CairoMakie

include(joinpath(@__DIR__, "mesh.jl"))
include(joinpath(@__DIR__, "solver.jl"))
include(joinpath(@__DIR__, "graph.jl"))
include(joinpath(@__DIR__, "model.jl"))
include(joinpath(@__DIR__, "train.jl"))

const NUMBER_OF_ITERATIONS = 10000
const BATCH_SIZE = 16
const LEARNING_RATE = 3e-3
const NUMBER_OF_TRAINING_PROBLEMS = 64
const ROLLOUT_STEPS = 30
const FIGURE_FOLDER = joinpath(@__DIR__, "figs")
const RESULT_FOLDER = joinpath(@__DIR__, "results")


# GPU check: one prediction and one gradient before committing to a long run
function check_gpu(model, problem)
    graph = problem.graph
    temperature = sample_initial_field(problem.mesh, MersenneTwister(5))
    boundary_values = zeros(Float32, graph.number_of_nodes)

    on_cpu = predict_step(model, temperature, graph, boundary_values)

    model_gpu, graph_gpu = cu(model), cu(graph)
    temperature_gpu, boundary_gpu = cu(temperature), cu(boundary_values)
    on_gpu = predict_step(model_gpu, temperature_gpu, graph_gpu, boundary_gpu)
    @assert isapprox(Array(on_gpu), on_cpu; rtol = 1e-3) "GPU and CPU predictions disagree"

    Zygote.gradient(model_gpu) do network
        residual_loss(predict_step(network, temperature_gpu, graph_gpu, boundary_gpu),
                      temperature_gpu, graph_gpu)
    end
    println("GPU check passed on ", CUDA.name(CUDA.device()))
end


# Training on the GPU, the pool of temperature fields stays on the CPU
function train_on_gpu(model, problems, generator)
    model = cu(model)
    rule = Optimisers.OptimiserChain(Optimisers.ClipGrad(1f0), Optimisers.Adam(LEARNING_RATE))
    optimiser_state = Optimisers.setup(rule, model)
    pool = [sample_initial_field(problem.mesh, generator) for problem in problems]
    loss_history = Float32[]
    current_learning_rate = LEARNING_RATE
    start_time = time()

    for iteration in 1:NUMBER_OF_ITERATIONS
        picks = randperm(generator, length(problems))[1:BATCH_SIZE]
        batch = cu(batch_graphs([problems[pick].graph for pick in picks]))
        temperature = cu(reduce(vcat, pool[picks]))
        boundary_values = cu(zeros(Float32, batch.number_of_nodes))

        loss, gradients = Zygote.withgradient(model) do network
            residual_loss(predict_step(network, temperature, batch, boundary_values), temperature, batch)
        end
        optimiser_state, model = Optimisers.update(optimiser_state, model, gradients[1])
        push!(loss_history, loss)

        # First half learns single steps, second half also sees its own rollout states
        reset_probability = iteration <= NUMBER_OF_ITERATIONS ÷ 2 ? 1.0 : 0.1
        prediction = Array(predict_step(model, temperature, batch, boundary_values))
        offset = 0
        for pick in picks
            number_of_nodes = problems[pick].graph.number_of_nodes
            pool[pick] = rand(generator) < reset_probability ?
                sample_initial_field(problems[pick].mesh, generator) :
                prediction[offset+1:offset+number_of_nodes]
            offset += number_of_nodes
        end

        if iteration == NUMBER_OF_ITERATIONS ÷ 2 || iteration == 3 * NUMBER_OF_ITERATIONS ÷ 4
            current_learning_rate *= 0.5
            Optimisers.adjust!(optimiser_state, current_learning_rate)
        end

        if iteration == 1 || iteration % 500 == 0
            rate = round(iteration / (time() - start_time); digits = 2)
            println("iteration ", iteration, "  loss ", loss, "  iterations per second ", rate)
            save_model(joinpath(RESULT_FOLDER, "checkpoint.jls"), adapt(Array, model))
            flush(stdout)
        end
    end

    return adapt(Array, model), loss_history
end


# A problem that also keeps its conductivity and source for plotting
function make_example(seed; domain_length = DEFAULT_DOMAIN_LENGTH)
    generator = MersenneTwister(seed)
    mesh = build_mesh(; domain_length = domain_length, seed = seed)
    conductivity = sample_conductivity(mesh, generator)
    source = sample_source(mesh, generator)
    system = assemble_system(mesh, conductivity, source)
    graph = build_graph(mesh, system, DEFAULT_TIME_STEP)
    initial = sample_initial_field(mesh, generator)
    return (; mesh, system, graph, conductivity, source, initial)
end


# Solver and model trajectories from the same starting field
function rollout(model, example, number_of_steps)
    number_of_nodes = example.graph.number_of_nodes
    cache = prepare_step(example.system, example.mesh.is_boundary, DEFAULT_TIME_STEP)
    exact = solve_trajectory(Float64.(example.initial), cache, zeros(number_of_nodes), number_of_steps)

    predicted = zeros(Float32, number_of_nodes, number_of_steps + 1)
    predicted[:, 1] = example.initial
    for step in 1:number_of_steps
        predicted[:, step+1] = predict_step(model, predicted[:, step], example.graph,
                                            zeros(Float32, number_of_nodes))
    end
    return exact, predicted
end


relative_errors(exact, predicted) =
    [norm(predicted[:, step] .- exact[:, step]) / norm(exact[:, step]) for step in 2:size(exact, 2)]


# Error of one step divided by how much the field changes, 1.0 means no better than doing nothing
function mean_step_error(model, examples)
    return mean(examples) do example
        exact, predicted = rollout(model, example, 1)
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


function draw_field!(position, mesh, values, title, colormap, limits)
    axis = Axis(position; title = title, aspect = DataAspect())
    return mesh!(axis, permutedims(mesh.positions), permutedims(mesh.triangles);
                 color = values, colormap = colormap, colorrange = limits, shading = NoShading)
end


# Conductivity and source are constant on each triangle, so corners are not shared
function plot_material(example)
    mesh = example.mesh
    number_of_triangles = size(mesh.triangles, 2)
    corners = permutedims(mesh.positions[:, vec(mesh.triangles)])
    faces = permutedims(reshape(1:3*number_of_triangles, 3, number_of_triangles))

    figure = Figure(size = (900, 400))
    for (column, values, title) in ((1, example.conductivity, "Conductivity"),
                                    (3, example.source, "Heat source"))
        axis = Axis(figure[1, column]; title = title, aspect = DataAspect())
        drawn = mesh!(axis, corners, faces; color = repeat(values; inner = 3), shading = NoShading)
        Colorbar(figure[1, column+1], drawn)
    end
    save(joinpath(FIGURE_FOLDER, "material.png"), figure)
end


# Rows are times, columns are solver, network and absolute error
function plot_fields(example, exact, predicted, file_name)
    figure = Figure(size = (1200, 950))
    number_of_steps = size(exact, 2) - 1
    for (row, step) in enumerate((1, number_of_steps ÷ 3, number_of_steps))
        truth = exact[:, step+1]
        guess = predicted[:, step+1]
        difference = abs.(guess .- truth)
        limits = extrema(truth)

        solver_plot = draw_field!(figure[row, 1], example.mesh, truth, "Solver, step $step", :inferno, limits)
        draw_field!(figure[row, 2], example.mesh, guess, "PI-GNN, step $step", :inferno, limits)
        Colorbar(figure[row, 3], solver_plot)
        error_plot = draw_field!(figure[row, 4], example.mesh, difference, "Absolute error", :viridis,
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


function main()
    @assert CUDA.functional() "No GPU found: choose a GPU under Runtime, Change runtime type"
    CUDA.allowscalar(false)
    mkpath(FIGURE_FOLDER)
    mkpath(RESULT_FOLDER)

    generator = MersenneTwister(1)
    training_problems = make_problems(NUMBER_OF_TRAINING_PROBLEMS, generator)
    unseen_examples = [make_example(seed) for seed in 1001:1016]

    untrained_model = init_model(generator)
    check_gpu(untrained_model, training_problems[1])
    println("untrained one step error: ", mean_step_error(untrained_model, unseen_examples))

    model, loss_history = train_on_gpu(untrained_model, training_problems, generator)
    save_model(joinpath(RESULT_FOLDER, "model.jls"), model)
    save_model(joinpath(RESULT_FOLDER, "loss_history.jls"), loss_history)
    println("trained one step error: ", mean_step_error(model, unseen_examples))

    plot_loss(loss_history)

    small = unseen_examples[1]
    plot_material(small)
    exact, predicted = rollout(model, small, ROLLOUT_STEPS)
    plot_fields(small, exact, predicted, "fields.png")

    large = make_example(2001; domain_length = 2.0)
    large_exact, large_predicted = rollout(model, large, ROLLOUT_STEPS)
    plot_fields(large, large_exact, large_predicted, "fields_large.png")

    plot_rollout_error(relative_errors(exact, predicted), relative_errors(large_exact, large_predicted))
    println("Figures saved in ", FIGURE_FOLDER)
end

main()