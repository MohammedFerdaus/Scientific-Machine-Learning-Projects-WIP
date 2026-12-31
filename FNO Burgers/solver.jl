using Random
using LinearAlgebra
using SparseArrays

const DEFAULT_TIME_STEP = 2 * DEFAULT_SPACING^2
const MINIMUM_CONDUCTIVITY = 0.2
const MAXIMUM_CONDUCTIVITY = 1.0

function _sample_conductivity_value(generator)
    return MINIMUM_CONDUCTIVITY + rand(generator) * (MAXIMUM_CONDUCTIVITY - MINIMUM_CONDUCTIVITY)
end

function _sample_circle(positions, generator)
    domain_length = maximum(@view positions[1, :])
    centre_x = rand(generator) * domain_length
    
    centre_y = rand(generator) * domain_length
    radius = (0.1 + 0.2 * rand(generator)) * domain_length

    return centre_x, centre_y, radius
end

function sample_conductivity(mesh, generator; number_of_patches = 3)
    positions = mesh.positions
    triangles = mesh.triangles
    number_of_triangles = size(triangles, 2)

    background = _sample_conductivity_value(generator)
    conductivity = fill(background, number_of_triangles)

    for _ in 1:number_of_patches
        centre_x, centre_y, radius = _sample_circle(positions, generator)
        radius_sq = radius^2
        patch_value = _sample_conductivity_value(generator)

        for t in 1:number_of_triangles
            i1, i2, i3 = triangles[1, t], triangles[2, t], triangles[3, t]
            
            cx = (positions[1, i1] + positions[1, i2] + positions[1, i3]) / 3.0
            cy = (positions[2, i1] + positions[2, i2] + positions[2, i3]) / 3.0
            
            if (cx - centre_x)^2 + (cy - centre_y)^2 <= radius_sq
                conductivity[t] = patch_value
            end
        end
    end

    return conductivity
end

function sample_source(mesh, generator; strength = 10.0)
    positions = mesh.positions
    triangles = mesh.triangles
    number_of_triangles = size(triangles, 2)

    source = zeros(Float64, number_of_triangles)
    centre_x, centre_y, radius = _sample_circle(positions, generator)
    radius_sq = radius^2

    for t in 1:number_of_triangles
        i1, i2, i3 = triangles[1, t], triangles[2, t], triangles[3, t]
        
        cx = (positions[1, i1] + positions[1, i2] + positions[1, i3]) / 3.0
        cy = (positions[2, i1] + positions[2, i2] + positions[2, i3]) / 3.0
        
        if (cx - centre_x)^2 + (cy - centre_y)^2 <= radius_sq
            source[t] = strength
        end
    end

    return source
end

function triangle_stiffness(positions, vertex_indices, conductivity)
    i1, i2, i3 = vertex_indices
    x1, y1 = positions[1, i1], positions[2, i1]
    x2, y2 = positions[1, i2], positions[2, i2]
    x3, y3 = positions[1, i3], positions[2, i3]

    b = (y2 - y3, y3 - y1, y1 - y2)
    c = (x3 - x2, x1 - x3, x2 - x1)

    area = abs(triangle_area(positions, vertex_indices))
    scale = conductivity / (4.0 * area)

    local_matrix = Matrix{Float64}(undef, 3, 3)
    for r in 1:3
        for col in 1:3
            local_matrix[r, col] = scale * (b[r] * b[col] + c[r] * c[col])
        end
    end

    return local_matrix
end

function assemble_system(mesh, conductivity, source)
    positions = mesh.positions
    triangles = mesh.triangles
    
    number_of_nodes = size(positions, 2)
    number_of_triangles = size(triangles, 2)

    capacity = zeros(Float64, number_of_nodes)
    load = zeros(Float64, number_of_nodes)

    row_indices = Int[]
    column_indices = Int[]
    values = Float64[]
    
    sizehint!(row_indices, 9 * number_of_triangles)
    sizehint!(column_indices, 9 * number_of_triangles)
    sizehint!(values, 9 * number_of_triangles)

    for t in 1:number_of_triangles
        vertex_indices = (triangles[1, t], triangles[2, t], triangles[3, t])
        area = abs(triangle_area(positions, vertex_indices))
        local_matrix = triangle_stiffness(positions, vertex_indices, conductivity[t])

        c_contrib = area / 3.0
        f_contrib = source[t] * area / 3.0

        for r in 1:3
            gr = vertex_indices[r]
            capacity[gr] += c_contrib
            load[gr] += f_contrib
            for col in 1:3
                gc = vertex_indices[col]
                push!(row_indices, gr)
                push!(column_indices, gc)
                push!(values, local_matrix[r, col])
            end
        end
    end

    stiffness = sparse(row_indices, column_indices, values, number_of_nodes, number_of_nodes)
    return (capacity = capacity, stiffness = stiffness, load = load)
end

function prepare_step(system, is_boundary, time_step)
    capacity = system.capacity
    stiffness = system.stiffness
    load = system.load

    free_nodes = findall(!, is_boundary)
    fixed_nodes = findall(is_boundary)

    step_matrix = Diagonal(capacity ./ time_step) + stiffness
    free_block = Symmetric(step_matrix[free_nodes, free_nodes])
    factorization = cholesky(free_block)
    coupling = step_matrix[free_nodes, fixed_nodes]
    
    return (
        free_nodes = free_nodes,
        fixed_nodes = fixed_nodes,
        
        step_matrix = step_matrix,
        factorization = factorization,
        
        coupling = coupling,
        capacity = capacity,
        load = load,
        time_step = time_step)
end

function implicit_step(temperature, cache, boundary_values)
    next_temperature = copy(boundary_values)

    free = cache.free_nodes
    fixed = cache.fixed_nodes
    capacity = cache.capacity
    load = cache.load
    time_step = cache.time_step

    rhs = (capacity[free] ./ time_step) .* temperature[free] .+ load[free]
    if !isempty(fixed)
        rhs .-= cache.coupling * boundary_values[fixed]
    end

    next_temperature[free] = cache.factorization \ rhs
    return next_temperature
end

function solve_trajectory(initial_temperature, cache, boundary_values, number_of_steps)
    number_of_nodes = length(initial_temperature)
    trajectory = Matrix{Float64}(undef, number_of_nodes, number_of_steps + 1)
    trajectory[:, 1] = initial_temperature

    for step in 1:number_of_steps
        prev = @view trajectory[:, step]
        trajectory[:, step + 1] = implicit_step(prev, cache, boundary_values)
    end

    return trajectory
end