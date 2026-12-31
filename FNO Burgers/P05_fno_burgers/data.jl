using Random
using Statistics
using Serialization
using CUDA
# Uses spectral_forward and spectral_inverse from fft.jl, which the entry-point file includes first

const VISCOSITY = 0.1
const FINAL_TIME = 1.0
const FINE_GRID_SIZE = 1024        # Where phi at time zero is sampled, fine enough to avoid aliasing
const COARSE_GRID_SIZE = 64        # Training resolution
const DENSE_GRID_SIZE = 256        # Resolution-invariance test
const SAMPLE_COUNT = 1000
const TRAIN_COUNT = 800
const VALIDATION_COUNT = 100
const TEST_COUNT = SAMPLE_COUNT - TRAIN_COUNT - VALIDATION_COUNT
const INITIAL_MODE_COUNT = 8       # Highest Fourier mode in the random initial conditions
const INITIAL_PEAK_AMPLITUDE = 1.0
const DATA_SEED = 1234
const USE_GPU = CUDA.functional()

function sample_initial_coefficients(rng, sample_count)
    mode_numbers = collect(1:INITIAL_MODE_COUNT)
    real_part = randn(rng, Float64, INITIAL_MODE_COUNT, sample_count)
    imaginary_part = randn(rng, Float64, INITIAL_MODE_COUNT, sample_count)
    return (real_part + im * imaginary_part) ./ mode_numbers
end

function synthesize_from_modes(mode_values, grid_size)
    sample_count = size(mode_values, 2)
    zero_mode = zeros(ComplexF64, 1, 1, sample_count)
    scaled_modes = reshape(grid_size .* mode_values, 1, size(mode_values, 1), sample_count)
    spectrum = cat(zero_mode, scaled_modes; dims = 2)
    return spectral_inverse(spectrum, grid_size)
end

function rescale_coefficients(coefficients)
    initial_state = synthesize_from_modes(coefficients, FINE_GRID_SIZE)
    peak_values = maximum(abs.(initial_state); dims = 2)
    scale_factors = reshape(INITIAL_PEAK_AMPLITUDE ./ peak_values, 1, :)
    return coefficients .* scale_factors
end

function exact_final_state(coefficients, grid_size; final_time = FINAL_TIME)
    mode_numbers = collect(1:INITIAL_MODE_COUNT)
    potential_modes = coefficients ./ (im .* mode_numbers)
    potential = synthesize_from_modes(potential_modes, FINE_GRID_SIZE)
    shifted_potential = potential .- minimum(potential; dims = 2)
    initial_phi = exp.(-shifted_potential ./ (2 * VISCOSITY))
    kept_modes = DENSE_GRID_SIZE ÷ 2
    phi_spectrum = spectral_forward(initial_phi, kept_modes)
    wavenumbers = reshape(collect(0:kept_modes-1), 1, :, 1)
    decayed_spectrum = phi_spectrum .* exp.(-VISCOSITY .* wavenumbers .^ 2 .* final_time)
    output_modes = min(grid_size ÷ 2, kept_modes)
    convention_factor = grid_size / FINE_GRID_SIZE
    phi_values = spectral_inverse(decayed_spectrum[:, 1:output_modes, :] .* convention_factor, grid_size)
    slope_spectrum = (im .* wavenumbers) .* decayed_spectrum
    slope_values = spectral_inverse(slope_spectrum[:, 1:output_modes, :] .* convention_factor, grid_size)
    return -2 * VISCOSITY .* slope_values ./ phi_values
end

function generate_dataset(rng)
    coefficients = rescale_coefficients(sample_initial_coefficients(rng, SAMPLE_COUNT))
    input_coarse = synthesize_from_modes(coefficients, COARSE_GRID_SIZE)
    input_dense = synthesize_from_modes(coefficients, DENSE_GRID_SIZE)
    target_coarse = exact_final_state(coefficients, COARSE_GRID_SIZE)
    target_dense = exact_final_state(coefficients, DENSE_GRID_SIZE)
    return (input_coarse = input_coarse, target_coarse = target_coarse,
            input_dense = input_dense, target_dense = target_dense)
end

function split_dataset(dataset)
    train_range = 1:TRAIN_COUNT
    validation_range = TRAIN_COUNT+1:TRAIN_COUNT+VALIDATION_COUNT
    test_range = TRAIN_COUNT+VALIDATION_COUNT+1:SAMPLE_COUNT
    pick(inputs, targets, range) = (input = inputs[:, :, range], target = targets[:, :, range])
    train = pick(dataset.input_coarse, dataset.target_coarse, train_range)
    validation = pick(dataset.input_coarse, dataset.target_coarse, validation_range)
    test = pick(dataset.input_coarse, dataset.target_coarse, test_range)
    test_dense = pick(dataset.input_dense, dataset.target_dense, test_range)
    return (train = train, validation = validation, test = test, test_dense = test_dense)
end

function fit_scalars(train_split)
    input_scale = sqrt(mean(abs2, train_split.input))
    target_scale = sqrt(mean(abs2, train_split.target))
    return (input_scale = input_scale, target_scale = target_scale)
end

function apply_scaling(split, scalars)
    scaled_input = Float32.(split.input ./ scalars.input_scale)
    scaled_target = Float32.(split.target ./ scalars.target_scale)
    return (input = scaled_input, target = scaled_target)
end

function move_to_device(array)
    return USE_GPU ? CuArray(array) : array
end

function batch_indices(sample_count, batch_size, rng)
    shuffled = randperm(rng, sample_count)
    return collect.(Iterators.partition(shuffled, batch_size))
end

function take_batch(split, indices)
    return (split.input[:, :, indices], split.target[:, :, indices])
end

function load_or_generate_dataset(path)
    if isfile(path)
        return deserialize(path)
    end
    rng = Xoshiro(DATA_SEED)
    dataset = generate_dataset(rng)
    mkpath(dirname(path))
    serialize(path, dataset)
    return dataset
end

function prepare_data(path)
    dataset = load_or_generate_dataset(path)
    splits = split_dataset(dataset)
    scalars = fit_scalars(splits.train)
    function prepare_split(split)
        scaled = apply_scaling(split, scalars)
        return (input = move_to_device(scaled.input), target = move_to_device(scaled.target))
    end
    return (train = prepare_split(splits.train),
            validation = prepare_split(splits.validation),
            test = prepare_split(splits.test),
            test_dense = prepare_split(splits.test_dense),
            scalars = scalars)
end