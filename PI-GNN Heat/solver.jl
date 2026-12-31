using Random
using LinearAlgebra
using SparseArrays

const DEFAULT_TIME_STEP = 2 * DEFAULT_SPACING^2
const MINIMUM_CONDUCTIVITY = 0.2
const MAXIMUM_CONDUCTIVITY = 1.0

random_conductivity(generator) =
    MINIMUM_CONDUCTIVITY + rand(generator) * (MAXIMUM_CONDUCTIVITY - MINIMUM_CONDUCTIVITY)

function random_circle_mask(mesh, generator)
    domain_length = maximum(mesh.positions[1, :])
    centre_x = rand(generator) * domain_length
    centre_y = rand(generator) * domain_length
    radius = (0.1 + 0.2 * rand(generator)) * domain_length

    return map(eachcol(mesh.triangles)) do vertices
        centroid_x = sum(mesh.positions[1, vertices]) / 3
        centroid_y = sum(mesh.positions[2, vertices]) / 3
        (centroid_x - centre_x)^2 + (centroid_y - centre_y)^2 <= radius^2
    end
end

function sample_conductivity(mesh, generator; number_of_patches = 3)
    conductivity = fill(random_conductivity(generator), size(mesh.triangles, 2))
    for _ in 1:number_of_patches
        inside = random_circle_mask(mesh, generator)
        conductivity[inside] .= random_conductivity(generator)
    end
    
    return conductivity
end

sample_source(mesh, generator; strength = 10.0) = strength .* random_circle_mask(mesh, generator)

function triangle_stiffness(positions, vertex_indices, conductivity)
    x = [positions[1, node] for node in vertex_indices]
    y = [positions[2, node] for node in vertex_indices]
    
    b_values = [y[2] - y[3], y[3] - y[1], y[1] - y[2]]
    c_values = [x[3] - x[2], x[1] - x[3], x[2] - x[1]]
    area = triangle_area(positions, vertex_indices)
    
    return conductivity .* (b_values * b_values' .+ c_values * c_values') ./ (4 * area)
end

function assemble_system(mesh, conductivity, source)
    number_of_nodes = size(mesh.positions, 2)
    capacity = zeros(number_of_nodes)
    load = zeros(number_of_nodes)
    row_indices, column_indices, values = Int[], Int[], Float64[]

    for (triangle, vertices) in enumerate(eachcol(mesh.triangles))
        local_matrix = triangle_stiffness(mesh.positions, vertices, conductivity[triangle])
        area = triangle_area(mesh.positions, vertices)

        for local_row in 1:3
            capacity[vertices[local_row]] += area / 3
            load[vertices[local_row]] += source[triangle] * area / 3
            for local_column in 1:3
                push!(row_indices, vertices[local_row])
                push!(column_indices, vertices[local_column])
                push!(values, local_matrix[local_row, local_column])
            end
        end
    end

    stiffness = sparse(row_indices, column_indices, values, number_of_nodes, number_of_nodes)
    
    return (capacity = capacity, stiffness = stiffness, load = load)
end

function prepare_step(system, is_boundary, time_step)
    free_nodes = findall(.!is_boundary)
    fixed_nodes = findall(is_boundary)
    step_matrix = spdiagm(0 => system.capacity ./ time_step) + system.stiffness

    return (free_nodes = free_nodes,
            fixed_nodes = fixed_nodes,
            factorization = cholesky(Symmetric(step_matrix[free_nodes, free_nodes])),
            coupling = step_matrix[free_nodes, fixed_nodes],
            capacity = system.capacity,
            load = system.load,
            time_step = time_step)
end


function implicit_step(temperature, cache, boundary_values)
    free, fixed = cache.free_nodes, cache.fixed_nodes
    right_hand_side = cache.capacity[free] ./ cache.time_step .* temperature[free] .+ cache.load[free]
    right_hand_side .-= cache.coupling * boundary_values[fixed]

    next_temperature = Float64.(boundary_values)
    next_temperature[free] = cache.factorization \ right_hand_side
    
    return next_temperature
end

function solve_trajectory(initial_temperature, cache, boundary_values, number_of_steps)
    trajectory = zeros(length(initial_temperature), number_of_steps + 1)
    trajectory[:, 1] = initial_temperature
    for step in 1:number_of_steps
        trajectory[:, step+1] = implicit_step(trajectory[:, step], cache, boundary_values)
    end
    
    return trajectory
end
