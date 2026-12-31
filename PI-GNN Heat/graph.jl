using SparseArrays
using NNlib

const NODE_FEATURE_COUNT = 4
const EDGE_FEATURE_COUNT = 4

function build_edges(stiffness)
    rows, columns, entries = findnz(stiffness)
    upper = rows .< columns
    conductance = Float32.(-entries[upper])

    return (senders = vcat(columns[upper], rows[upper]),
            receivers = vcat(rows[upper], columns[upper]),
            conductance = vcat(conductance, conductance))
end

function build_graph(mesh, system, time_step; spacing = DEFAULT_SPACING)
    edges = build_edges(system.stiffness)
    number_of_nodes = size(mesh.positions, 2)
    
    half = length(edges.senders) ÷ 2
    capacity = Float32.(system.capacity)
    
    load = Float32.(system.load)
    is_boundary = Vector{Bool}(mesh.is_boundary)
    
    step_over_capacity = Float32.(time_step ./ system.capacity)
    inverse_step = Float32.(system.capacity ./ time_step)

    total_conductance = zeros(Float32, number_of_nodes)
    for (receiver, value) in zip(edges.receivers, edges.conductance)
        total_conductance[receiver] += value
    end

    node_static = permutedims(hcat(Float32.(system.capacity ./ spacing^2),
                                   step_over_capacity .* load,
                                   Float32.(is_boundary)))
    offsets = Float32.((mesh.positions[:, edges.senders] .- mesh.positions[:, edges.receivers]) ./ spacing)
    edge_static = vcat(permutedims(edges.conductance), offsets)

    return (senders = edges.senders,
            receivers = edges.receivers,
            conductance = edges.conductance,
            forward_conductance = permutedims(edges.conductance[1:half]),
        
            node_static = node_static,
            edge_static = edge_static,
            capacity = capacity,
            load = load,
        
            is_boundary = is_boundary,
            free_mask = Float32.(.!is_boundary),
            step_over_capacity = step_over_capacity,
            inverse_step = inverse_step,
        
            residual_scale = 1f0 ./ (inverse_step .+ total_conductance),
            number_of_nodes = number_of_nodes)
end

node_features(temperature, graph) = vcat(reshape(temperature, 1, :), graph.node_static)

function edge_features(temperature, graph)
    difference = NNlib.gather(temperature, graph.senders) .- NNlib.gather(temperature, graph.receivers)
    
    return vcat(graph.edge_static, reshape(difference, 1, :))
end

function batch_graphs(graphs)
    offsets = cumsum([graph.number_of_nodes for graph in graphs]) .-
              [graph.number_of_nodes for graph in graphs]
    halves = [length(graph.senders) ÷ 2 for graph in graphs]
    forward = [1:half for half in halves]
    backward = [half+1:2half for half in halves]

    join_nodes(field) = reduce(vcat, [getproperty(graph, field) for graph in graphs])
    join_indices(field) = reduce(vcat, vcat(
        [getproperty(graph, field)[range] .+ offset for (graph, range, offset) in zip(graphs, forward, offsets)],
        [getproperty(graph, field)[range] .+ offset for (graph, range, offset) in zip(graphs, backward, offsets)]))

    conductance = reduce(vcat, vcat(
        [graph.conductance[range] for (graph, range) in zip(graphs, forward)],
        [graph.conductance[range] for (graph, range) in zip(graphs, backward)]))
    
    edge_static = reduce(hcat, vcat(
        [graph.edge_static[:, range] for (graph, range) in zip(graphs, forward)],
        [graph.edge_static[:, range] for (graph, range) in zip(graphs, backward)]))

    return (senders = join_indices(:senders),
            receivers = join_indices(:receivers),
            conductance = conductance,
            forward_conductance = reduce(hcat, [graph.forward_conductance for graph in graphs]),
            node_static = reduce(hcat, [graph.node_static for graph in graphs]),
            edge_static = edge_static,
            capacity = join_nodes(:capacity),
            load = join_nodes(:load),
            is_boundary = join_nodes(:is_boundary),
            free_mask = join_nodes(:free_mask),
            step_over_capacity = join_nodes(:step_over_capacity),
            inverse_step = join_nodes(:inverse_step),
            residual_scale = join_nodes(:residual_scale),
            number_of_nodes = sum(graph.number_of_nodes for graph in graphs))
end
