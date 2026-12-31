include("fft.jl")
include("data.jl")
include("model.jl")
using Optimisers
using Zygote
using Random
using Statistics
using Printf
using CUDA

const DATA_PATH = joinpath(@__DIR__, "data", "burgers_dataset.jls")
const CHECKPOINT_PATH = joinpath(@__DIR__, "data", "fno_checkpoint.jls")
const BATCH_SIZE = 20
const EPOCH_COUNT = 500
const BASE_LEARNING_RATE = 1.0f-3
const LEARNING_RATE_DECAY = 0.5f0
const DECAY_INTERVAL = 100         
const GLOBAL_SEED = 1234
const LOG_INTERVAL = 10

function learning_rate_for_epoch(epoch)
    completed_intervals = floor(Int, (epoch - 1) / DECAY_INTERVAL)
    
    return BASE_LEARNING_RATE * LEARNING_RATE_DECAY ^ completed_intervals
end

function training_step(parameters, optimizer_state, input_batch, target_batch)
    result = Zygote.withgradient(candidate -> batch_loss(candidate, input_batch, target_batch), parameters)
    gradients = result.grad[1]
    optimizer_state, parameters = Optimisers.update(optimizer_state, parameters, gradients)
    
    return (parameters, optimizer_state, result.val)
end

function train_model(config, prepared; epoch_count = EPOCH_COUNT, batch_size = BATCH_SIZE,
                     seed = GLOBAL_SEED, log_interval = LOG_INTERVAL)
    rng = Xoshiro(seed)
    parameters = initialize_parameters(rng, config)
    
    optimizer_state = Optimisers.setup(Optimisers.Adam(BASE_LEARNING_RATE), parameters)
    history = (train_loss = Float32[], validation_loss = Float32[])
    
    best_validation = Inf32
    best_parameters = map_arrays(parameters, copy)
    
    sample_count = size(prepared.train.input, 3)

    for epoch in 1:epoch_count
        Optimisers.adjust!(optimizer_state, learning_rate_for_epoch(epoch))
        
        batches = batch_indices(sample_count, batch_size, rng)
        batch_losses = Float32[]
        
        for indices in batches
            input_batch, target_batch = take_batch(prepared.train, indices)
            parameters, optimizer_state, loss_value =
                training_step(parameters, optimizer_state, input_batch, target_batch)
            push!(batch_losses, loss_value)
        end
        
        train_loss = mean(batch_losses)
        validation_loss = batch_loss(parameters, prepared.validation.input, prepared.validation.target)
        
        push!(history.train_loss, train_loss)
        push!(history.validation_loss, validation_loss)
        
        if validation_loss < best_validation
            best_validation = validation_loss
            best_parameters = map_arrays(parameters, copy)
        end
        
        if epoch % log_interval == 0
            @printf("Epoch %4d  train %.4e  validation %.4e  lr %.2e\n",
                    epoch, train_loss, validation_loss, learning_rate_for_epoch(epoch))
        end
    end

    return (parameters = best_parameters, history = history)
end

function main()
    USE_GPU || error("No working NVIDIA GPU found. Run CUDA.versioninfo() to see why.")
    println("Training on GPU: ", CUDA.name(CUDA.device()))
    
    prepared = prepare_data(DATA_PATH)
    result = train_model(DEFAULT_CONFIG, prepared)
    
    test_error = batch_loss(result.parameters, prepared.test.input, prepared.test.target)
    @printf("Test relative L2 error: %.4e\n", test_error)
    
    save_checkpoint(CHECKPOINT_PATH, result.parameters, DEFAULT_CONFIG, prepared.scalars, result.history)
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end