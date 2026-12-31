using Test
using LinearAlgebra
using Random
using Statistics

# Staged loading: include whatever exists so far, without ever including a file twice
if isfile(joinpath(@__DIR__, "train.jl"))
    include("train.jl")          # Includes fft.jl, data.jl and model.jl itself
else
    include("fft.jl")
    isfile(joinpath(@__DIR__, "data.jl")) && include("data.jl")
    isfile(joinpath(@__DIR__, "model.jl")) && include("model.jl")
end

const TEST_SEED = 99
const TEST_DATA_PATH = joinpath(@__DIR__, "data", "burgers_dataset.jls")
const FLOAT64_TOLERANCE = 1e-10
const FLOAT32_TOLERANCE = 1e-4
const GRADIENT_TOLERANCE = 1e-6
const SMALL_CONFIG = (channels = 8, kept_modes = 4, layer_count = 2)

# ---------- Helpers ----------

function finite_difference_check(loss_function, container, selector;
                                 coordinate_count = 8, step = 1e-6, rng = Xoshiro(TEST_SEED))
    analytic_tree = Zygote.gradient(loss_function, container)[1]
    analytic_array = selector(analytic_tree)
    target_array = selector(container)
    coordinates = rand(rng, 1:length(target_array), coordinate_count)
    worst_error = 0.0
    for index in coordinates
        original = target_array[index]
        target_array[index] = original + step
        plus_loss = loss_function(container)
        target_array[index] = original - step
        minus_loss = loss_function(container)
        target_array[index] = original
        numeric = (plus_loss - minus_loss) / (2 * step)
        # The floor of 1e-3 stops entries with a true gradient of zero from failing on round-off
        scale = max(abs(numeric), abs(analytic_array[index]), 1e-3)
        worst_error = max(worst_error, abs(numeric - analytic_array[index]) / scale)
    end
    return worst_error
end

function with_backend(body, backend)
    previous = ACTIVE_BACKEND[]
    try
        ACTIVE_BACKEND[] = backend
        return body()
    finally
        ACTIVE_BACKEND[] = previous
    end
end

function spectral_derivative(values, order)
    point_count = size(values, 2)
    wavenumbers = reshape(vcat(0:point_count÷2-1, -point_count÷2:-1), 1, :, 1)
    multiplier = (im .* wavenumbers) .^ order
    return real.(ifft(multiplier .* fft(values, 2), 2))
end

# ---------- Group 1: own FFT ----------

@testset "own FFT" begin
    rng = Xoshiro(TEST_SEED)
    @test bit_reversal_order(8) == [1, 5, 3, 7, 2, 6, 4, 8]
    signal = randn(rng, ComplexF64, 64)
    @test dft_naive(signal) ≈ fft(signal)
    for length_value in (8, 64), direction in (FORWARD_DIRECTION, INVERSE_DIRECTION)
        sample = randn(rng, ComplexF64, length_value)
        @test fft_recursive(sample, direction) ≈ dft_naive(sample; direction = direction)
    end
    @test_throws AssertionError fft_recursive(randn(rng, ComplexF64, 12))

    array = randn(rng, ComplexF64, 8, 16, 4)
    for dimension in 1:3
        @test fft_along_dimension(array, dimension) ≈ fft(array, dimension)
        @test fft_along_dimension(array, dimension, INVERSE_DIRECTION) ≈ bfft(array, dimension)
    end

    x = randn(rng, ComplexF64, 32)
    y = randn(rng, ComplexF64, 32)
    X = fft_along_dimension(x, 1)
    @test fft_along_dimension(X, 1, INVERSE_DIRECTION) ./ 32 ≈ x
    @test sum(abs2, x) ≈ sum(abs2, X) / 32
    @test dot(X, y) ≈ dot(x, fft_along_dimension(y, 1, INVERSE_DIRECTION))
end

# ---------- Group 2: spectral primitives and gradients ----------

@testset "spectral primitives" begin
    rng = Xoshiro(TEST_SEED)
    x = randn(rng, 2, 32, 3)
    for backend in (:library, :own)
        with_backend(backend) do
            @test spectral_forward(x, 6) ≈ fft(x, 2)[:, 1:6, :]
        end
    end

    spectrum = randn(rng, ComplexF64, 2, 6, 3)
    library_result = with_backend(() -> spectral_inverse(spectrum, 32), :library)
    own_result = with_backend(() -> spectral_inverse(spectrum, 32), :own)
    @test library_result ≈ own_result

    smooth(point_count) = [sin(t) + 0.5 * cos(3t) - 0.25 * sin(5t) + 0.1
                           for t in 2pi .* (0:point_count-1) ./ point_count]
    signal_64 = reshape(smooth(64), 1, :, 1)
    signal_256 = reshape(smooth(256), 1, :, 1)
    @test spectral_inverse(spectral_forward(signal_64, 6), 64) ≈ signal_64
    # Unnormalized coefficients grow with the input length, so rescale by 256 / 64
    @test spectral_inverse(spectral_forward(signal_64, 6) .* (256 / 64), 256) ≈ signal_256

    forward_weights = rand(rng, 2, 6, 3)
    inverse_weights = randn(rng, 2, 32, 3)
    packed = randn(rng, 2, 6, 3, 2)
    forward_loss(values) = sum(forward_weights .* abs2.(spectral_forward(values, 6)))
    inverse_loss(parts) = sum(inverse_weights .*
        spectral_inverse(complex.(parts[:, :, :, 1], parts[:, :, :, 2]), 32))
    for backend in (:library, :own)
        with_backend(backend) do
            @test finite_difference_check(forward_loss, copy(x), identity) < GRADIENT_TOLERANCE
            @test finite_difference_check(inverse_loss, copy(packed), identity;
                                          coordinate_count = 20) < GRADIENT_TOLERANCE
        end
    end
end

# ---------- Group 3: Cole-Hopf data ----------

if @isdefined(prepare_data)
@testset "data generator" begin
    coefficients = rescale_coefficients(sample_initial_coefficients(Xoshiro(TEST_SEED), 20))
    initial_state = synthesize_from_modes(coefficients, COARSE_GRID_SIZE)
    final_state = exact_final_state(coefficients, DENSE_GRID_SIZE)

    @test maximum(abs.(mean(initial_state; dims = 2))) < FLOAT64_TOLERANCE
    fine_state = synthesize_from_modes(coefficients, FINE_GRID_SIZE)
    @test all(isapprox.(maximum(abs.(fine_state); dims = 2), INITIAL_PEAK_AMPLITUDE))
    @test all(isfinite, final_state)
    @test maximum(abs.(mean(final_state; dims = 2))) < 1e-8
    @test all(maximum(abs.(final_state); dims = 2) .<= INITIAL_PEAK_AMPLITUDE + 1e-8)
    coarse_final = exact_final_state(coefficients, COARSE_GRID_SIZE)
    @test maximum(abs.(coarse_final .- final_state[:, 1:4:end, :])) < 1e-8

    # PDE residual: u_t + u u_x - nu u_xx = 0
    time_step = 1e-4
    plus_state = exact_final_state(coefficients, DENSE_GRID_SIZE; final_time = FINAL_TIME + time_step)
    minus_state = exact_final_state(coefficients, DENSE_GRID_SIZE; final_time = FINAL_TIME - time_step)
    time_derivative = (plus_state .- minus_state) ./ (2 * time_step)
    residual = time_derivative .+ final_state .* spectral_derivative(final_state, 1) .-
               VISCOSITY .* spectral_derivative(final_state, 2)
    @test maximum(abs.(residual)) < 1e-5 * maximum(abs.(time_derivative))

    prepared = prepare_data(TEST_DATA_PATH)
    @test size(prepared.train.input, 3) == TRAIN_COUNT
    @test size(prepared.validation.input, 3) == VALIDATION_COUNT
    @test size(prepared.test.input, 3) == TEST_COUNT
    @test size(prepared.test_dense.input, 3) == TEST_COUNT
    @test isapprox(sqrt(mean(abs2, Array(prepared.train.input))), 1; rtol = 1e-3)
    @test eltype(prepared.train.input) == Float32

    guess = Array(prepared.test.input) .* (prepared.scalars.input_scale / prepared.scalars.target_scale)
    truth = Array(prepared.test.target)
    baseline = sqrt.(sum(abs2, guess .- truth; dims = (1, 2))) ./ sqrt.(sum(abs2, truth; dims = (1, 2)))
    println("Trivial baseline error the model must beat: ", mean(baseline))
end
end

# ---------- Group 4: model ----------

if @isdefined(initialize_parameters)
@testset "model" begin
    rng = Xoshiro(TEST_SEED)
    @test count_parameters(initialize_parameters(rng, DEFAULT_CONFIG)) == 541121
    small_parameters = map_arrays(initialize_parameters(rng, SMALL_CONFIG), leaf -> Float64.(Array(leaf)))
    input = randn(rng, 1, 64, 3)
    @test size(fno_forward(small_parameters, input)) == (1, 64, 3)
    @test size(fno_forward(small_parameters, randn(rng, 1, 256, 3))) == (1, 256, 3)

    weight, bias, values = randn(rng, 3, 4), randn(rng, 3, 1, 1), randn(rng, 4, 10, 2)
    @test pointwise_linear(weight, bias, values)[:, 7, 2] ≈ weight * values[:, 7, 2] .+ bias[:, 1, 1]

    identity_real = repeat(reshape(Matrix{Float64}(I, 3, 3), 3, 3, 1), 1, 1, 5)
    channel_values = randn(rng, 3, 32, 2)
    @test spectral_convolution(identity_real, zero(identity_real), channel_values) ≈
          spectral_inverse(spectral_forward(channel_values, 5), 32)

    @test fno_forward(small_parameters, circshift(input, (0, 5, 0))) ≈
          circshift(fno_forward(small_parameters, input), (0, 5, 0))

    target = randn(rng, 1, 64, 3)
    prediction = randn(rng, 1, 64, 3)
    @test maximum(relative_l2_per_sample(target, target)) < 1e-5
    @test relative_l2_per_sample(2 .* target, target) ≈ ones(3)
    @test relative_l2_per_sample(7 .* prediction, 7 .* target) ≈ relative_l2_per_sample(prediction, target)

    loss_function = parameters -> batch_loss(parameters, input, target)
    selectors = (
        parameters -> parameters.lifting.weight,
        parameters -> parameters.fourier_layers[1].spectral_real,
        parameters -> parameters.fourier_layers[2].spectral_imaginary,
        parameters -> parameters.fourier_layers[1].pointwise_weight,
        parameters -> parameters.fourier_layers[2].pointwise_bias,
        parameters -> parameters.projection.weight,
    )
    for selector in selectors
        @test finite_difference_check(loss_function, small_parameters, selector) < GRADIENT_TOLERANCE
    end

    library_output = fno_forward(small_parameters, input)
    own_output = with_backend(() -> fno_forward(small_parameters, input), :own)
    @test maximum(abs.(library_output .- own_output)) < FLOAT64_TOLERANCE

    if USE_GPU
        cpu_parameters = map_arrays(small_parameters, leaf -> Float32.(leaf))
        device_parameters = map_arrays(cpu_parameters, move_to_device)
        cpu_output = fno_forward(cpu_parameters, Float32.(input))
        device_output = Array(fno_forward(device_parameters, move_to_device(Float32.(input))))
        @test maximum(abs.(cpu_output .- device_output)) < FLOAT32_TOLERANCE
    end
end
end

# ---------- Group 5: training sanity ----------

if @isdefined(train_model)
@testset "training" begin
    prepared = prepare_data(TEST_DATA_PATH)
    ten = (input = prepared.train.input[:, :, 1:10], target = prepared.train.target[:, :, 1:10])
    tiny = (train = ten, validation = ten)
    result = train_model(DEFAULT_CONFIG, tiny; epoch_count = 400, batch_size = 10, log_interval = 100)
    @test result.history.train_loss[end] < 0.05
    @test result.history.train_loss[end] < result.history.train_loss[1]
end
end