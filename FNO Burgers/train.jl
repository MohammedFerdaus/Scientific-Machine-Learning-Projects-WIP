using NNlib
using Zygote
using Optimisers
using Random
using Serialization

const DEFAULT_ITERATIONS = 20000
const DEFAULT_BATCH_SIZE = 8
const DEFAULT_LEARNING_RATE = 3e-3
const DEFAULT_RESET_PROBABILITY = 0.05   

function sample_initial_field(mesh, generator; number_of_modes = 4)
    positions = mesh.positions
    number_of_nodes = size(positions, 2)
    domain_length = maximum(@view positions[1, :])

    field = zeros(Float64, number_of_nodes)
    for mode_x in 1:number_of_modes
        for mode_y in 1:number_of_modes
            amplitude = (2.0 * rand(generator) - 1.0) / (mode_x * mode_y)
            for i in 1:number_of_nodes
                x = positions[1, i]
                y = positions[2, i]
                field[i] += amplitude * sin(mode_x * π * x / domain_length) * sin(mode_y * π * y / domain_length)
            end
        end
    end
    
    field[mesh.is_boundary] .= 0.0
    
    return Float32.(field)
end

function make_problems(number_of_problems, generator; time_step = DEFAULT_TIME_STEP)
    problems = Vector{NamedTuple}(undef, number_of_problems)
    for i in 1:number_of_problems
        seed = rand(generator, UInt64)
        mesh = build_mesh(; seed = seed)
        
        conductivity = sample_conductivity(mesh, generator)
        source = sample_source(mesh, generator)
        system = assemble_system(mesh, conductivity, source)
        
        graph = build_graph(mesh, system, time_step)
        problems[i] = (mesh = mesh, system = system, graph = graph)
    end
    
    return problems
end

function residual_loss(next_temperature, temperature, graph)
    temp_32 = Float32.(temperature)
    next_32 = Float32.(next_temperature)

    exchange = graph.conductance .* (next_32[graph.senders] .- next_32[graph.receivers])
    net_exchange = vec(NNlib.scatter(+, reshape(exchange, 1, :), graph.receivers; dstsize = (1, graph.number_of_nodes)))
    
    total_conductance = vec(NNlib.scatter(+, reshape(graph.conductance, 1, :), graph.receivers; dstsize = (1, graph.number_of_nodes)))
    inv_dt_capacity = graph.capacity ./ graph.time_step
   
    storage = inv_dt_capacity .* (next_32 .- temp_32)
    residual = storage .- net_exchange .- graph.load
   
    scaled = residual ./ (inv_dt_capacity .+ total_conductance)
    free_mask = .!graph.is_boundary
    
    return sum((scaled .^ 2) .* Float32.(free_mask)) / max(sum(Float32.(free_mask)), 1.0f0)
end

function train_model(
    model,
    problems,
    generator;
    number_of_iterations = DEFAULT_ITERATIONS,
    batch_size = DEFAULT_BATCH_SIZE,
    learning_rate = DEFAULT_LEARNING_RATE,
    reset_probability = DEFAULT_RESET_PROBABILITY)
    
    num_problems = length(problems)
    actual_batch_size = min(batch_size, num_problems)

    pool = [sample_initial_field(p.mesh, generator) for p in problems]
    rule = OptimiserChain(ClipGrad(1.0), Adam(learning_rate))
    optimiser_state = Optimisers.setup(rule, model)
    loss_history = Float32[]
    sizehint!(loss_history, number_of_iterations)

    half_decay_iter = number_of_iterations ÷ 2
    three_quarter_decay_iter = (3 * number_of_iterations) ÷ 4
    current_lr = learning_rate

    for iter in 1:number_of_iterations
        picks = randperm(generator, num_problems)[1:actual_batch_size]
        batch = batch_graphs([problems[i].graph for i in picks])
        temperature = vcat([pool[i] for i in picks]...)
        boundary_values = zeros(Float32, batch.number_of_nodes)

        loss, grads = Zygote.withgradient(model) do m
            next_temp = predict_step(m, temperature, batch, boundary_values)
            residual_loss(next_temp, temperature, batch)
        end

        optimiser_state, model = Optimisers.update(optimiser_state, model, grads[1])
        push!(loss_history, Float32(loss))

        prediction = predict_step(model, temperature, batch, boundary_values)

        offset = 0
        for p_idx in picks
            n_nodes = problems[p_idx].graph.number_of_nodes
            if rand(generator) < reset_probability
                pool[p_idx] = sample_initial_field(problems[p_idx].mesh, generator)
            else
                pool[p_idx] = copy(prediction[offset+1:offset+n_nodes])
            end
            offset += n_nodes
        end

        if iter == half_decay_iter || iter == three_quarter_decay_iter
            current_lr *= 0.5
            Optimisers.adjust!(optimiser_state, current_lr)
        end

        if iter % 500 == 0 || iter == 1
            println("iter=", iter, " loss=", Float32(loss))
        end
    end

    return model, loss_history
end

save_model(path, model) = serialize(path, model)
load_model(path) = deserialize(path)