using FFTW
using Zygote
using CUDA

const ACTIVE_BACKEND = Ref(:library)
const FORWARD_DIRECTION = -1
const INVERSE_DIRECTION = 1

function roots_of_unity(count, period, direction)
    angles = direction * 2 * pi .* (0:count-1) ./ period
    return exp.(im .* angles)
end

function dft_naive(signal; direction=FORWARD_DIRECTION)
    transform_length = length(signal)
    all_roots = roots_of_unity(transform_length, transform_length, direction)
    exponent_table = collect(0:transform_length-1) * collect(0:transform_length-1)'
    dft_matrix = all_roots[mod.(exponent_table, transform_length) .+ 1]
    return dft_matrix * complex.(signal)
end

function fft_recursive(signal, direction=FORWARD_DIRECTION)
    transform_length = length(signal)
    @assert ispow2(transform_length) "Length must be a power of two"
    if transform_length == 1
        return complex.(signal)
    end
    even_part = fft_recursive(signal[1:2:end], direction)
    odd_part = fft_recursive(signal[2:2:end], direction)
    twiddles = roots_of_unity(transform_length ÷ 2, transform_length, direction)
    twiddled_odd = twiddles .* odd_part
    return [even_part .+ twiddled_odd; even_part .- twiddled_odd]
end

function bit_reversal_order(transform_length)
    bit_count = Int(log2(transform_length))
    order = [evalpoly(2, reverse(digits(index, base = 2, pad = bit_count))) + 1
             for index in 0:transform_length-1]
    return order
end

function fft_along_dimension(array, dimension, direction=FORWARD_DIRECTION)
    data = complex.(array)
    transform_length = size(data, dimension)
    @assert ispow2(transform_length) "Length must be a power of two"
    before_count = prod(size(data)[1:dimension-1])
    after_count = prod(size(data)[dimension+1:end])
    data = reshape(data, before_count, transform_length, after_count)
    data = data[:, bit_reversal_order(transform_length), :]
    span = 2
    while span <= transform_length
        half_span = span ÷ 2
        group_count = transform_length ÷ span
        cpu_twiddles = eltype(data).(roots_of_unity(half_span, span, direction))
        twiddles = similar(data, eltype(data), 1, half_span, 1, 1)
        copyto!(twiddles, reshape(cpu_twiddles, 1, half_span, 1, 1))
        blocks = reshape(data, before_count, half_span, 2, group_count, after_count)
        lower = blocks[:, :, 1, :, :]
        upper = blocks[:, :, 2, :, :] .* twiddles
        new_shape = (before_count, half_span, 1, group_count, after_count)
        combined = cat(reshape(lower .+ upper, new_shape), reshape(lower .- upper, new_shape); dims = 3)
        data = reshape(combined, before_count, transform_length, after_count)
        span *= 2
    end
    return reshape(data, size(array))
end

function complex_transform(array, dimension, direction)
    if ACTIVE_BACKEND[] == :library
        transform = direction == FORWARD_DIRECTION ? fft : bfft
        if array isa CuArray && ndims(array) == 3 && dimension == 2
            # Some CUDA.jl versions cannot transform a middle axis, so move it to the front and back
            moved = permutedims(complex.(array), (2, 1, 3))
            return permutedims(transform(moved, 1), (2, 1, 3))
        end
        return transform(complex.(array), dimension)
    elseif ACTIVE_BACKEND[] == :own
        return fft_along_dimension(array, dimension, direction)
    else
        error("Unknown backend: $(ACTIVE_BACKEND[])")
    end
end

function embed_modes(spectrum, full_length, use_mirror)
    kept_modes = size(spectrum, 2)
    @assert kept_modes <= full_length ÷ 2 "Too many modes for this grid"
    gap_length = use_mirror ? full_length - kept_modes - (kept_modes - 1) : full_length - kept_modes
    zero_gap = similar(spectrum, eltype(spectrum), size(spectrum, 1), gap_length, size(spectrum, 3))
    fill!(zero_gap, 0)
    if use_mirror
        mirrored = conj.(reverse(spectrum[:, 2:kept_modes, :]; dims = 2))
        return cat(spectrum, zero_gap, mirrored; dims = 2)
    else
        return cat(spectrum, zero_gap; dims = 2)
    end
end

function spectral_forward(signal, kept_modes)
    transformed = complex_transform(signal, 2, FORWARD_DIRECTION)
    return transformed[:, 1:kept_modes, :]
end

function spectral_inverse(spectrum, output_length)
    full_spectrum = embed_modes(spectrum, output_length, true)
    transformed = complex_transform(full_spectrum, 2, INVERSE_DIRECTION)
    return real.(transformed) ./ output_length
end

# Gradient rule for spectral_forward
Zygote.@adjoint function spectral_forward(signal, kept_modes)
    value = spectral_forward(signal, kept_modes)
    function spectral_forward_pullback(upstream)
        padded = embed_modes(upstream, size(signal, 2), false)
        unscaled_inverse = complex_transform(padded, 2, INVERSE_DIRECTION)
        signal_gradient = real.(unscaled_inverse)
        return (signal_gradient, nothing)
    end
    return value, spectral_forward_pullback
end

# Gradient rule for spectral_inverse
Zygote.@adjoint function spectral_inverse(spectrum, output_length)
    value = spectral_inverse(spectrum, output_length)
    function spectral_inverse_pullback(upstream)
        upstream_spectrum = complex_transform(complex.(upstream), 2, FORWARD_DIRECTION)
        kept_modes = size(spectrum, 2)
        factor = real(eltype(upstream_spectrum))(2 / output_length)   # Keeps Float32 as Float32
        scaled = upstream_spectrum[:, 1:kept_modes, :] .* factor
        scaled[:, 1:1, :] ./= 2                                        # Mode 0 has no mirror partner
        return (scaled, nothing)
    end
    return value, spectral_inverse_pullback
end