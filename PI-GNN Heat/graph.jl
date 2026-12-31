using SparseArrays

const NODE_FEATURE_COUNT = 4
const EDGE_FEATURE_COUNT = 4

function build_edges(stiffness)
    rows, columns, entries = findnz(stiffness)
    upper = rows .< columns

    forward_receivers = rows[upper]
    forward_senders = columns[upper]
    forward_conductance = Float32.(-entries[upper])

    senders = vcat(forward_senders, forward_receivers)
    receivers = vcat(forward_receivers, forward_senders)
    conductance = vcat(forward_conductance, forward_conductance)

    return (
        senders = senders,
        receivers = receivers,
        conductance = conductance)
end

function build_graph(mesh, system, time_step; spacing = DEFAULT_SPACING)
    edges = build_edges(system.stiffness)

    positions = Float32.(mesh.positions)
    capacity = Float32.(system.capacity)
    
    load = Float32.(system.load)
    is_boundary = Bool.(mesh.is_boundary)
    
    time_step_32 = Float32(time_step)
    spacing_32 = Float32(spacing)
    number_of_nodes = size(positions, 2)

    return (
        senders = edges.senders,
        receivers = edges.receivers,
        conductance = edges.conductance,
        positions = positions,
        capacity = capacity,
        load = load,
        is_boundary = is_boundary,
        time_step = time_step_32,
        spacing = spacing_32,
        number_of_nodes = number_of_nodes)
end

function node_features(temperature, graph)
    temp_32 = Float32.(temperature)
    row1 = temp_32
    row2 = graph.capacity ./ (graph.spacing^2)

    row3 = (graph.load .* graph.time_step) ./ graph.capacity
    row4 = Float32.(graph.is_boundary)

    return vcat(row1', row2', row3', row4')
    features[1, :] = row1
    features[2, :] = row2

    features[3, :] = row3
    features[4, :] = row4
    
    return features
end

function edge_features(temperature, graph)
    temp_32 = Float32.(temperature)
    senders = graph.senders
    
    receivers = graph.receivers
    num_edges = length(senders)

    offsets = graph.positions[:, senders] .- graph.positions[:, receivers]
    difference = temp_32[senders] .- temp_32[receivers]

    return vcat(
    graph.conductance',
    offsets[1, :]' ./ graph.spacing,
    offsets[2, :]' ./ graph.spacing,
    difference')
    
    return features
end

function batch_graphs(graphs)
    isempty(graphs) && error("batch_graphs requires at least one graph")

    first_graph = first(graphs)
    time_step = first_graph.time_step
    spacing = first_graph.spacing
    
    for g in graphs
        @assert g.time_step == time_step "All graphs must share the same time_step"
        @assert g.spacing == spacing "All graphs must share the same spacing"
    end

    node_counts = [g.number_of_nodes for g in graphs]
    node_offsets = cumsum(vcat(0, node_counts[1:end-1]))

    forward_senders = Vector{Int}[]
    backward_senders = Vector{Int}[]
    
    forward_receivers = Vector{Int}[]
    backward_receivers = Vector{Int}[]

    forward_conductance = Vector{Float32}[]
    backward_conductance = Vector{Float32}[]

    for (g, offset) in zip(graphs, node_offsets)
        E = length(g.conductance) ÷ 2
        
        push!(forward_senders, g.senders[1:E] .+ offset)
        push!(backward_senders, g.senders[E+1:2E] .+ offset)
        
        push!(forward_receivers, g.receivers[1:E] .+ offset)
        push!(backward_receivers, g.receivers[E+1:2E] .+ offset)
        
        push!(forward_conductance, g.conductance[1:E])
        push!(backward_conductance, g.conductance[E+1:2E])
    end

    senders = vcat(forward_senders..., backward_senders...)
    receivers = vcat(forward_receivers..., backward_receivers...)
    conductance = vcat(forward_conductance..., backward_conductance...)

    positions = hcat((g.positions for g in graphs)...)
    capacity = vcat((g.capacity for g in graphs)...)
    
    load = vcat((g.load for g in graphs)...)
    is_boundary = vcat((g.is_boundary for g in graphs)...)
    number_of_nodes = sum(node_counts)

    return (
        senders = senders,
        receivers = receivers,
        conductance = conductance,
        positions = positions,
        capacity = capacity,
        load = load,
        is_boundary = is_boundary,
        time_step = time_step,
        spacing = spacing,
        number_of_nodes = number_of_nodes)
end