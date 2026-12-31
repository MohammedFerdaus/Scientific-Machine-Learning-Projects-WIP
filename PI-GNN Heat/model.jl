using NNlib
using Random

const DEFAULT_HIDDEN_SIZE = 32
const DEFAULT_LAYER_COUNT = 4
const FLUX_SCALE = 0.05f0

function _glorot_uniform(generator, rows, columns)
    bound = Float32(sqrt(6.0 / (rows + columns)))
    
    return (2.0f0 .* rand(generator, Float32, rows, columns) .- 1.0f0) .* bound
end

function init_mlp(input_size, hidden_size, output_size, generator)
    first_weight = _glorot_uniform(generator, hidden_size, input_size)
    first_bias = zeros(Float32, hidden_size)
    
    second_weight = _glorot_uniform(generator, output_size, hidden_size)
    second_bias = zeros(Float32, output_size)
    
    return (first_weight = first_weight, first_bias = first_bias,
            second_weight = second_weight, second_bias = second_bias)
end

function apply_mlp(mlp, inputs)
    first_weight, first_bias, second_weight, second_bias = mlp
    hidden = gelu.(first_weight * inputs .+ first_bias)
    
    return second_weight * hidden .+ second_bias
end

function init_model(generator; hidden_size = DEFAULT_HIDDEN_SIZE, number_of_layers = DEFAULT_LAYER_COUNT)
    node_encoder = init_mlp(NODE_FEATURE_COUNT, hidden_size, hidden_size, generator)
    edge_encoder = init_mlp(EDGE_FEATURE_COUNT, hidden_size, hidden_size, generator)

    layers = ntuple(number_of_layers) do _
        (message = init_mlp(3 * hidden_size, hidden_size, hidden_size, generator),
         update = init_mlp(2 * hidden_size, hidden_size, hidden_size, generator))
    end

    raw_decoder = init_mlp(3 * hidden_size, hidden_size, 1, generator)
    decoder = merge(raw_decoder, (
        second_weight = zeros(Float32, 1, hidden_size),
        second_bias = zeros(Float32, 1)))

    return (
        node_encoder = node_encoder,
        edge_encoder = edge_encoder,
        layers = layers,
        decoder = decoder)
end

function encode(model, temperature, graph)
    node_hidden = apply_mlp(model.node_encoder, node_features(temperature, graph))
    edge_hidden = apply_mlp(model.edge_encoder, edge_features(temperature, graph))
    
    return node_hidden, edge_hidden
end

function _scatter_sum(values, indices, num_targets)
    feature_dim = size(values, 1)
    
    return NNlib.scatter(+, values, indices; dstsize = (feature_dim, num_targets))
end

function message_pass(layer, node_hidden, edge_hidden, graph)
    receiver_states = node_hidden[:, graph.receivers]
    sender_states = node_hidden[:, graph.senders]
    inputs = vcat(receiver_states, sender_states, edge_hidden)

    messages = apply_mlp(layer.message, inputs)
    summed = _scatter_sum(messages, graph.receivers, graph.number_of_nodes)
    change = apply_mlp(layer.update, vcat(node_hidden, summed))
    
    return node_hidden .+ change
end

function decode_flux(decoder, node_hidden, edge_hidden, graph)
    receiver_states = node_hidden[:, graph.receivers]
    sender_states = node_hidden[:, graph.senders]
    raw = apply_mlp(decoder, vcat(receiver_states, sender_states, edge_hidden))
    E = length(graph.conductance) ÷ 2

    raw_fwd = raw[:, 1:E]
    raw_rev = raw[:, E+1:2E]
    
    cond_fwd = reshape(graph.conductance[1:E], 1, E)
    forward = cond_fwd .* (0.5f0 .* (raw_fwd .- raw_rev)) * FLUX_SCALE
    
    return hcat(forward, .-forward)
end

function predict_step(model, temperature, graph, boundary_values)
    node_hidden, edge_hidden = encode(model, temperature, graph)

    for layer in model.layers
        node_hidden = message_pass(layer, node_hidden, edge_hidden, graph)
    end

    flux = decode_flux(model.decoder, node_hidden, edge_hidden, graph)
    net_flux = vec(_scatter_sum(flux, graph.receivers, graph.number_of_nodes))

    temp_32 = Float32.(temperature)
    boundary_32 = Float32.(boundary_values)
    candidate = temp_32 .+ (graph.time_step ./ graph.capacity) .* (graph.load .+ net_flux)

    return ifelse.(graph.is_boundary, boundary_32, candidate)
end