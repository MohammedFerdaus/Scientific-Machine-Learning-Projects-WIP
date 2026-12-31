using NNlib          # batched_mul and gelu
using Random
using Statistics
using Serialization
# Uses spectral_forward and spectral_inverse (fft.jl) and move_to_device (data.jl)

const DEFAULT_CONFIG = (channels = 64, kept_modes = 16, layer_count = 4)

map_arrays(leaf::AbstractArray, transform) = transform(leaf)
map_arrays(group::NamedTuple, transform) = map(field -> map_arrays(field, transform), group)
map_arrays(group::Tuple, transform) = map(field -> map_arrays(field, transform), group)

function count_parameters(parameters)
    total = Ref(0)
    map_arrays(parameters, leaf -> (total[] += length(leaf); leaf))
    return total[]
end

function xavier_uniform(rng, row_count, column_count)
    bound = Float32(sqrt(6 / (row_count + column_count)))
    return (2 .* rand(rng, Float32, row_count, column_count) .- 1) .* bound
end

function initialize_fourier_layer(rng, config)
    channels = config.channels
    kept_modes = config.kept_modes
    spectral_scale = Float32(sqrt(1 / (2 * channels)))
    spectral_real = spectral_scale .* randn(rng, Float32, channels, channels, kept_modes)
    spectral_imaginary = spectral_scale .* randn(rng, Float32, channels, channels, kept_modes)
    pointwise_weight = xavier_uniform(rng, channels, channels)
    pointwise_bias = zeros(Float32, channels, 1, 1)
    return (spectral_real = spectral_real, spectral_imaginary = spectral_imaginary,
            pointwise_weight = pointwise_weight, pointwise_bias = pointwise_bias)
end

function initialize_parameters(rng, config)
    channels = config.channels
    lifting = (weight = xavier_uniform(rng, channels, 1), bias = zeros(Float32, channels, 1, 1))
    fourier_layers = ntuple(index -> initialize_fourier_layer(rng, config), config.layer_count)
    projection = (weight = xavier_uniform(rng, 1, channels), bias = zeros(Float32, 1, 1, 1))
    parameters = (lifting = lifting, fourier_layers = fourier_layers, projection = projection)
    return map_arrays(parameters, move_to_device)
end

function pointwise_linear(weight, bias, values)
    input_channels, point_count, batch_count = size(values)
    flat_values = reshape(values, input_channels, :)
    mixed = weight * flat_values
    return reshape(mixed, size(weight, 1), point_count, batch_count) .+ bias
end

function spectral_convolution(spectral_real, spectral_imaginary, values)
    point_count = size(values, 2)
    spectrum = spectral_forward(values, size(spectral_real, 3))     # (channels, modes, batch)
    modes_last = permutedims(spectrum, (1, 3, 2))                   # (channels, batch, modes)
    weights = complex.(spectral_real, spectral_imaginary)           # (out, in, modes)
    mixed = batched_mul(weights, modes_last)                        # (out, batch, modes)
    mixed_spectrum = permutedims(mixed, (1, 3, 2))                  # (out, modes, batch)
    return spectral_inverse(mixed_spectrum, point_count)
end

function fourier_layer(layer, values, apply_activation)
    spectral_part = spectral_convolution(layer.spectral_real, layer.spectral_imaginary, values)
    pointwise_part = pointwise_linear(layer.pointwise_weight, layer.pointwise_bias, values)
    combined = spectral_part .+ pointwise_part
    return apply_activation ? gelu.(combined) : combined
end

function fno_forward(parameters, input)
    values = pointwise_linear(parameters.lifting.weight, parameters.lifting.bias, input)
    layer_count = length(parameters.fourier_layers)
    for (layer_index, layer) in enumerate(parameters.fourier_layers)
        values = fourier_layer(layer, values, layer_index < layer_count)
    end
    return pointwise_linear(parameters.projection.weight, parameters.projection.bias, values)
end

function relative_l2_per_sample(prediction, target)
    error_energy = sum(abs2, prediction .- target; dims = (1, 2))
    target_energy = sum(abs2, target; dims = (1, 2))
    return vec(sqrt.(error_energy .+ 1f-12) ./ sqrt.(target_energy))
end

function batch_loss(parameters, input, target)
    prediction = fno_forward(parameters, input)
    return mean(relative_l2_per_sample(prediction, target))
end

function save_checkpoint(path, parameters, config, scalars, history)
    cpu_parameters = map_arrays(parameters, Array)
    mkpath(dirname(path))
    serialize(path, (parameters = cpu_parameters, config = config, scalars = scalars, history = history))
end

function load_checkpoint(path)
    checkpoint = deserialize(path)
    return merge(checkpoint, (parameters = map_arrays(checkpoint.parameters, move_to_device),))
end