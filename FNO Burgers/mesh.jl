using Random

const DEFAULT_DOMAIN_LENGTH = 1.0
const DEFAULT_SPACING = 1.0 / 15
const DEFAULT_JITTER_FRACTION = 0.2

function generate_nodes(nodes_per_side, domain_length, jitter_fraction, generator)
    spacing = domain_length / (nodes_per_side - 1)
    number_of_nodes = nodes_per_side^2
    positions = Matrix{Float64}(undef, 2, number_of_nodes)

    for col in 1:nodes_per_side
        x_base = (col - 1) * spacing
        for row in 1:nodes_per_side
            y_base = (row - 1) * spacing
            node_index = (col - 1) * nodes_per_side + row

            x_position = x_base
            y_position = y_base

            if 1 < row < nodes_per_side && 1 < col < nodes_per_side
                x_shift = (2.0 * rand(generator) - 1.0) * jitter_fraction * spacing
                y_shift = (2.0 * rand(generator) - 1.0) * jitter_fraction * spacing
                
                x_position += x_shift
                y_position += y_shift
            end

            positions[1, node_index] = x_position
            positions[2, node_index] = y_position
        end
    end

    return positions
end

function triangulate(nodes_per_side)
    cells_per_side = nodes_per_side - 1
    number_of_cells = cells_per_side^2
    number_of_triangles = 2 * number_of_cells
    
    triangles = Matrix{Int}(undef, 3, number_of_triangles)
    triangle_index = 0

    node_id(row, col) = (col - 1) * nodes_per_side + row

    for cell_col in 1:cells_per_side
        for cell_row in 1:cells_per_side
            bottom_left  = node_id(cell_row,     cell_col)
            bottom_right = node_id(cell_row,     cell_col + 1)
            
            top_left = node_id(cell_row + 1, cell_col)
            top_right = node_id(cell_row + 1, cell_col + 1)

            if iseven(cell_row + cell_col)
                first_triangle = (bottom_left, bottom_right, top_right)
                second_triangle = (bottom_left, top_right, top_left)
            
            else
                first_triangle = (bottom_left, bottom_right, top_left)
                second_triangle = (bottom_right, top_right, top_left)
            end

            triangle_index += 1
            triangles[:, triangle_index] .= first_triangle

            triangle_index += 1
            triangles[:, triangle_index] .= second_triangle
        end
    end

    return triangles
end

function flag_boundary(nodes_per_side)
    number_of_nodes = nodes_per_side^2
    is_boundary = falses(number_of_nodes)

    for col in 1:nodes_per_side
        for row in 1:nodes_per_side
            node_index = (col - 1) * nodes_per_side + row
            on_edge = (row == 1) || (row == nodes_per_side) || (col == 1) || (col == nodes_per_side)
            is_boundary[node_index] = on_edge
        end
    end

    return is_boundary
end

function triangle_area(positions, vertex_indices)
    i1, i2, i3 = vertex_indices
    x1, y1 = positions[1, i1], positions[2, i1]
    
    x2, y2 = positions[1, i2], positions[2, i2]
    x3, y3 = positions[1, i3], positions[2, i3]

    signed_area = 0.5 * ((x2 - x1) * (y3 - y1) - (x3 - x1) * (y2 - y1))
    return signed_area
end

function build_mesh(;
    domain_length = DEFAULT_DOMAIN_LENGTH,
    spacing = DEFAULT_SPACING,
    jitter_fraction = DEFAULT_JITTER_FRACTION,
    seed = 42)

    generator = MersenneTwister(seed)
    nodes_per_side = round(Int, domain_length / spacing) + 1

    positions = generate_nodes(nodes_per_side, domain_length, jitter_fraction, generator)
    triangles = triangulate(nodes_per_side)
    is_boundary = flag_boundary(nodes_per_side)

    return (
        positions = positions,
        triangles = triangles,
        is_boundary = is_boundary,
        nodes_per_side = nodes_per_side)
end