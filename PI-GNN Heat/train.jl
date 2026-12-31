using Random
using NNlib
using Zygote
using Optimisers
using Adapt
using Serialization

const DEFAULT_ITERATIONS = 10000
const DEFAULT_BATCH_SIZE = 16
const DEFAULT_LEARNING_RATE = 3e-3

function sample_initial_field(mesh, generator; number_of_modes = 4)
    x = mesh.positions[1, :]
    y = mesh.positions[2, :]
    
    domain_length = maximum(x)
    field = zeros(length(x))

    for mode_x in 1:number_of_modes, mode_y in 1:number_of_modes
        amplitude = (2 * rand(generator) - 1) / (mode_x * mode_y)
        field .+= amplitude .* sinpi.(mode_x .* x ./ domain_length) .* sinpi.(mode_y .* y ./ domain_length)
    end

    field[mesh.is_boundary] .= 0
    return Float32.(field)
end

function make_problem(seed; domain_length = DEFAULT_DOMAIN_LENGTH, time_step = DEFAULT_TIME_STEP)
    generator = MersenneTwister(seed)
    mesh = build_mesh(; domain_length = domain_length, seed = seed)
    
    conductivity = sample_conductivity(mesh, generator)
    source = sample_source(mesh, generator)
    
    system = assemble_system(mesh, conductivity, source)
    graph = build_graph(mesh, system, time_step)
    
    return (; mesh, system, graph, conductivity, source)
end

make_problems(number_of_problems, generator) =
    [make_problem(rand(generator, 1:10^9)) for _ in 1:number_of_problems]


function residual_loss(next_temperature, temperature, graph)
    difference = NNlib.gather(next_temperature, graph.senders) .-
                 NNlib.gather(next_temperature, graph.receivers)
    exchange = reshape(graph.conductance .* difference, 1, :)
    net_exchange = vec(sum_into_receivers(exchange, graph))

    residual = graph.inverse_step .* (next_temperature .- temperature) .- net_exchange .- graph.load
    scaled = residual .* graph.residual_scale .* graph.free_mask

    return sum(abs2, scaled) / Zygote.dropgrad(sum(graph.free_mask))
end

function train_model(model, problems, generator;
                     number_of_iterations = DEFAULT_ITERATIONS,
                     batch_size = DEFAULT_BATCH_SIZE,
                     learning_rate = DEFAULT_LEARNING_RATE,
                     device = identity,
                     checkpoint_path = nothing,
                     report_interval = 500)
    
    model = device(model)
    rule = Optimisers.OptimiserChain(Optimisers.ClipGrad(1f0), Optimisers.Adam(learning_rate))
    optimiser_state = Optimisers.setup(rule, model)
    pool = [sample_initial_field(problem.mesh, generator) for problem in problems]
    loss_history = Float32[]
    current_learning_rate = learning_rate
    start_time = time()

    for iteration in 1:number_of_iterations
        picks = randperm(generator, length(problems))[1:min(batch_size, length(problems))]
        graph = device(batch_graphs([problems[pick].graph for pick in picks]))
        
        temperature = device(reduce(vcat, pool[picks]))
        boundary_values = device(zeros(Float32, graph.number_of_nodes))

        loss, gradients = Zygote.withgradient(model) do network
            prediction = predict_step(network, temperature, graph, boundary_values)
            residual_loss(prediction, temperature, graph)
        end
        
        optimiser_state, model = Optimisers.update(optimiser_state, model, gradients[1])
        push!(loss_history, loss)

        reset_probability = iteration <= number_of_iterations ÷ 2 ? 1.0 : 0.1
        prediction = Array(predict_step(model, temperature, graph, boundary_values))
        offset = 0
        for pick in picks
            number_of_nodes = problems[pick].graph.number_of_nodes
            pool[pick] = rand(generator) < reset_probability ?
                sample_initial_field(problems[pick].mesh, generator) :
                prediction[offset+1:offset+number_of_nodes]
            offset += number_of_nodes
        end

        if iteration == number_of_iterations ÷ 2 || iteration == 3 * number_of_iterations ÷ 4
            current_learning_rate /= 2
            Optimisers.adjust!(optimiser_state, current_learning_rate)
        end

        if iteration == 1 || iteration % report_interval == 0
            rate = round(iteration / (time() - start_time); digits = 2)
            println("iteration ", iteration, "  loss ", loss, "  iterations per second ", rate)
            isnothing(checkpoint_path) || save_model(checkpoint_path, adapt(Array, model))
            flush(stdout)
        end
    end

    return adapt(Array, model), loss_history
end

save_model(path, model) = serialize(path, model)
load_model(path) = deserialize(path)
