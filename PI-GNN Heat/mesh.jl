using Random

const DEFAULT_DOMAIN_LENGTH = 1.0
const DEFAULT_SPACING = 1.0 / 15
const DEFAULT_JITTER_FRACTION = 0.2

function generate_nodes(nodes_per_side, domain_length, jitter_fraction, generator)
    spacing = domain_length / (nodes_per_side - 1)
    positions = zeros(Float64, 2, nodes_per_side^2)

    for column in 1:nodes_per_side, row in 1:nodes_per_side
        node = (column - 1) * nodes_per_side + row
        positions[1, node] = (column - 1) * spacing
        positions[2, node] = (row - 1) * spacing

        if 1 < row < nodes_per_side && 1 < column < nodes_per_side
            positions[1, node] += (2 * rand(generator) - 1) * jitter_fraction * spacing
            positions[2, node] += (2 * rand(generator) - 1) * jitter_fraction * spacing
        end
    end

    return positions
end

function triangulate(nodes_per_side)
    cells_per_side = nodes_per_side - 1
    triangles = zeros(Int, 3, 2 * cells_per_side^2)
    node(row, column) = (column - 1) * nodes_per_side + row
    triangle = 0

    for column in 1:cells_per_side, row in 1:cells_per_side
        bottom_left = node(row, column)
        bottom_right = node(row, column + 1)
        top_left = node(row + 1, column)
        top_right = node(row + 1, column + 1)

        if iseven(row + column)
            pair = ([bottom_left, bottom_right, top_right], [bottom_left, top_right, top_left])
        else
            pair = ([bottom_left, bottom_right, top_left], [bottom_right, top_right, top_left])
        end

        for vertices in pair
            triangle += 1
            triangles[:, triangle] = vertices
        end
    end

    return triangles
end


function flag_boundary(nodes_per_side)
    on_edge(index) = index == 1 || index == nodes_per_side
    
    return vec([on_edge(row) || on_edge(column) for row in 1:nodes_per_side, column in 1:nodes_per_side])
end

function triangle_area(positions, vertex_indices)
    first_node, second_node, third_node = vertex_indices
    x1, y1 = positions[1, first_node], positions[2, first_node]
    x2, y2 = positions[1, second_node], positions[2, second_node]
    x3, y3 = positions[1, third_node], positions[2, third_node]
    return 0.5 * ((x2 - x1) * (y3 - y1) - (x3 - x1) * (y2 - y1))
end

function build_mesh(; domain_length = DEFAULT_DOMAIN_LENGTH, spacing = DEFAULT_SPACING,
                    jitter_fraction = DEFAULT_JITTER_FRACTION, seed = 42)
    generator = MersenneTwister(seed)
    nodes_per_side = round(Int, domain_length / spacing) + 1

    return (positions = generate_nodes(nodes_per_side, domain_length, jitter_fraction, generator),
            triangles = triangulate(nodes_per_side),
            is_boundary = flag_boundary(nodes_per_side),
            nodes_per_side = nodes_per_side)
end
