include("train.jl")
using CairoMakie
using Statistics
using Random
using Printf

const KMAX_VALUES = [4, 8, 12, 16, 24, 32]
const SWEEP_SEEDS = [1, 2, 3]            # Several seeds, because single runs are noisy
const SWEEP_EPOCH_COUNT = 200            # Shorter than the main run to keep the sweep affordable
const FIGURES_DIR = joinpath(@__DIR__, "figs")
const SUMMARY_PATH = joinpath(FIGURES_DIR, "summary.txt")
const EXAMPLE_COUNT = 3

periodic_grid(point_count) = collect(range(0, 2pi; length = point_count + 1))[1:end-1]

function cpu_errors(parameters, input, target)
    prediction = fno_forward(parameters, input)
    return Array(relative_l2_per_sample(prediction, target))
end

# Error of the lazy guess u(T) = u0
function trivial_baseline_errors(split, scalars)
    rescaled_input = split.input .* Float32(scalars.input_scale / scalars.target_scale)
    return Array(relative_l2_per_sample(rescaled_input, split.target))
end

function run_resolution_test(parameters, prepared)
    coarse_errors = cpu_errors(parameters, prepared.test.input, prepared.test.target)
    dense_errors = cpu_errors(parameters, prepared.test_dense.input, prepared.test_dense.target)
    baseline_coarse = trivial_baseline_errors(prepared.test, prepared.scalars)
    baseline_dense = trivial_baseline_errors(prepared.test_dense, prepared.scalars)
    return (coarse_errors = coarse_errors, dense_errors = dense_errors,
            baseline_coarse = baseline_coarse, baseline_dense = baseline_dense)
end

function error_profile_over_x(parameters, split)
    prediction = fno_forward(parameters, split.input)
    absolute_error = abs.(prediction .- split.target)
    return Array(vec(mean(absolute_error; dims = (1, 3))))
end

function run_kmax_sweep(prepared)
    coarse_errors = zeros(length(KMAX_VALUES), length(SWEEP_SEEDS))
    dense_errors = zeros(length(KMAX_VALUES), length(SWEEP_SEEDS))
    for (row, kmax) in enumerate(KMAX_VALUES)
        config = merge(DEFAULT_CONFIG, (kept_modes = kmax,))
        for (column, seed) in enumerate(SWEEP_SEEDS)
            println("Sweep: kmax = $kmax, seed = $seed")
            result = train_model(config, prepared; epoch_count = SWEEP_EPOCH_COUNT,
                                 seed = seed, log_interval = SWEEP_EPOCH_COUNT)
            coarse_errors[row, column] =
                mean(cpu_errors(result.parameters, prepared.test.input, prepared.test.target))
            dense_errors[row, column] =
                mean(cpu_errors(result.parameters, prepared.test_dense.input, prepared.test_dense.target))
        end
    end
    return (kmax_values = KMAX_VALUES, coarse_errors = coarse_errors, dense_errors = dense_errors)
end

function plot_examples(parameters, prepared)
    figure = Figure(size = (1000, 300 * EXAMPLE_COUNT))
    scalars = prepared.scalars
    for sample_index in 1:EXAMPLE_COUNT
        for (column, split, grid_size) in ((1, prepared.test, COARSE_GRID_SIZE),
                                           (2, prepared.test_dense, DENSE_GRID_SIZE))
            grid = periodic_grid(grid_size)
            one_input = split.input[:, :, sample_index:sample_index]
            input_values = vec(Array(one_input)) .* scalars.input_scale
            true_values = vec(Array(split.target[:, :, sample_index:sample_index])) .* scalars.target_scale
            predicted_values = vec(Array(fno_forward(parameters, one_input))) .* scalars.target_scale
            axis = Axis(figure[sample_index, column];
                        title = "Sample $sample_index, $grid_size points", xlabel = "x", ylabel = "u")
            lines!(axis, grid, input_values; label = "input u0")
            lines!(axis, grid, true_values; label = "truth")
            lines!(axis, grid, predicted_values; label = "prediction", linestyle = :dash)
            if sample_index == 1 && column == 1
                axislegend(axis)
            end
        end
    end
    return figure
end

function plot_error_profile(coarse_profile, dense_profile)
    figure = Figure(size = (1000, 400))
    axis = Axis(figure[1, 1]; title = "Error across the domain", xlabel = "x",
                ylabel = "mean absolute error (scaled units)")
    lines!(axis, periodic_grid(length(coarse_profile)), coarse_profile; label = "64 points")
    lines!(axis, periodic_grid(length(dense_profile)), dense_profile; label = "256 points", linestyle = :dash)
    axislegend(axis)
    return figure
end

function plot_kmax_sweep(sweep)
    coarse_means = vec(mean(sweep.coarse_errors; dims = 2))
    coarse_stds = vec(std(sweep.coarse_errors; dims = 2))
    dense_means = vec(mean(sweep.dense_errors; dims = 2))
    dense_stds = vec(std(sweep.dense_errors; dims = 2))
    figure = Figure(size = (800, 500))
    axis = Axis(figure[1, 1]; title = "Error against k_max", xlabel = "k_max",
                ylabel = "mean relative L2 error", yscale = log10)
    for (means, stds, label, marker) in ((coarse_means, coarse_stds, "64 points", :circle),
                                         (dense_means, dense_stds, "256 points", :utriangle))
        scatter!(axis, sweep.kmax_values, means; label = label, marker = marker)
        lower = min.(stds, 0.99 .* means)     # A bar must not reach zero on a log axis
        errorbars!(axis, sweep.kmax_values, means, lower, stds)
    end
    axislegend(axis)
    return figure
end

function write_summary(path, parameter_count, resolution, sweep)
    mkpath(dirname(path))
    open(path, "w") do file
        println(file, "Parameters: $parameter_count")
        println(file, "Main run: seed $GLOBAL_SEED, $EPOCH_COUNT epochs")
        println(file, "Sweep: seeds $SWEEP_SEEDS, $SWEEP_EPOCH_COUNT epochs")
        println(file, "\nPer-sample relative L2 error on the test set")
        for (name, errors, baseline) in (("64 points", resolution.coarse_errors, resolution.baseline_coarse),
                                         ("256 points", resolution.dense_errors, resolution.baseline_dense))
            @printf(file, "%s: mean %.3e, median %.3e, max %.3e, baseline mean %.3e\n",
                    name, mean(errors), median(errors), maximum(errors), mean(baseline))
        end
        println(file, "\nkmax  coarse mean  coarse std  dense mean  dense std")
        for (row, kmax) in enumerate(sweep.kmax_values)
            coarse = sweep.coarse_errors[row, :]
            dense = sweep.dense_errors[row, :]
            @printf(file, "%4d  %.3e    %.3e   %.3e   %.3e\n",
                    kmax, mean(coarse), std(coarse), mean(dense), std(dense))
        end
        println(file, "\nOnly $(length(SWEEP_SEEDS)) seeds per setting, so small differences may be run-to-run noise.")
    end
end

function main()
    isfile(CHECKPOINT_PATH) || error("No checkpoint found. Run train.jl first.")
    prepared = prepare_data(DATA_PATH)
    checkpoint = load_checkpoint(CHECKPOINT_PATH)
    resolution = run_resolution_test(checkpoint.parameters, prepared)
    coarse_profile = error_profile_over_x(checkpoint.parameters, prepared.test)
    dense_profile = error_profile_over_x(checkpoint.parameters, prepared.test_dense)
    sweep = run_kmax_sweep(prepared)

    mkpath(FIGURES_DIR)
    save(joinpath(FIGURES_DIR, "examples.png"), plot_examples(checkpoint.parameters, prepared))
    save(joinpath(FIGURES_DIR, "error_profile.png"), plot_error_profile(coarse_profile, dense_profile))
    save(joinpath(FIGURES_DIR, "kmax_sweep.png"), plot_kmax_sweep(sweep))
    write_summary(SUMMARY_PATH, count_parameters(checkpoint.parameters), resolution, sweep)
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end