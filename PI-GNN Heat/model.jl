using Random
using NNlib
using Zygote

const DEFAULT_HIDDEN_SIZE = 32
const DEFAULT_LAYER_COUNT = 4
const FLUX_SCALE = 0.05f0   # Keeps early flux predictions small

function glorot_uniform(generator, rows, columns)
    limit = sqrt(6f0 / (rows + columns))
    return limit .* (2f0 .* rand(generator, Float32, rows, columns) .- 1f0)
end

init_mlp(input_size, hidden_size, output_size, generator) =
    (first_weight = glorot_uniform(generator, hidden_size, input_size),
     first_bias = zeros(Float32, hidden_size),
     
    second_weight = glorot_uniform(generator, output_size, hidden_size),
     second_bias = zeros(Float32, output_size))

apply_mlp(mlp, inputs) =
    mlp.second_weight * NNlib.gelu.(mlp.first_weight * inputs .+ mlp.first_bias) .+ mlp.second_bias

function init_model(generator; hidden_size = DEFAULT_HIDDEN_SIZE, number_of_layers = DEFAULT_LAYER_COUNT)
    node_encoder = init_mlp(NODE_FEATURE_COUNT, hidden_size, hidden_size, generator)
    edge_encoder = init_mlp(EDGE_FEATURE_COUNT, hidden_size, hidden_size, generator)

    layers = ntuple(number_of_layers) do _
        (message = init_mlp(3 * hidden_size, hidden_size, hidden_size, generator),
         update = init_mlp(2 * hidden_size, hidden_size, hidden_size, generator))
    end

    raw_decoder = init_mlp(3 * hidden_size, hidden_size, 1, generator)
    decoder = merge(raw_decoder, (second_weight = zeros(Float32, 1, hidden_size),))

    return (node_encoder = node_encoder, edge_encoder = edge_encoder,
            layers = layers, decoder = decoder)
end

sum_into_receivers(values, graph) =
    NNlib.scatter(+, values, graph.receivers; dstsize = (size(values, 1), graph.number_of_nodes))

edge_inputs(node_hidden, edge_hidden, graph) =
    vcat(NNlib.gather(node_hidden, graph.receivers),
         NNlib.gather(node_hidden, graph.senders),
         edge_hidden)

function encode(model, temperature, graph)
    nodes = Zygote.dropgrad(node_features(temperature, graph))
    edges = Zygote.dropgrad(edge_features(temperature, graph))
    
    return apply_mlp(model.node_encoder, nodes), apply_mlp(model.edge_encoder, edges)
end

function message_pass(layer, node_hidden, edge_hidden, graph)
    messages = apply_mlp(layer.message, edge_inputs(node_hidden, edge_hidden, graph))
    summed = sum_into_receivers(messages, graph)
    
    return node_hidden .+ apply_mlp(layer.update, vcat(node_hidden, summed))
end

function decode_flux(decoder, node_hidden, edge_hidden, graph)
    raw = apply_mlp(decoder, edge_inputs(node_hidden, edge_hidden, graph))
    half = size(raw, 2) ÷ 2
    forward = graph.forward_conductance .* (raw[:, 1:half] .- raw[:, half+1:end]) .* (0.5f0 * FLUX_SCALE)
    
    return hcat(forward, -forward)
end

function predict_step(model, temperature, graph, boundary_values)
    node_hidden, edge_hidden = encode(model, temperature, graph)
    for layer in model.layers
        node_hidden = message_pass(layer, node_hidden, edge_hidden, graph)
    end

    flux = decode_flux(model.decoder, node_hidden, edge_hidden, graph)
    net_flux = vec(sum_into_receivers(flux, graph))
    candidate = temperature .+ graph.step_over_capacity .* (net_flux .+ graph.load)

    return graph.free_mask .* candidate .+ (1f0 .- graph.free_mask) .* boundary_values
end
