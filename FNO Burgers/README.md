# Project 05 — FNO for 1D Viscous Burgers

Part of the SciML Foundations series — a structured sequence of scientific machine learning projects in Julia.

**Series:** Phase 1 Foundations (Projects 1–7)
1. PINN — Harmonic Oscillator
2. NODE — Lotka-Volterra Neural ODE
3. DeepONet — Anti-derivative Operator
4. PINN — 1D Wave Equation
5. FNO — 1D Burgers Equation ← you are here
6. PI-GNN — 2D Heat Conduction
7. DeepONet — ODE Solution Operator

---

## The Problem

The 1D viscous Burgers equation on a periodic domain, with viscosity $`\nu = 0.1`$:

```math
\frac{\partial u}{\partial t} + u\,\frac{\partial u}{\partial x} = \nu\,\frac{\partial^2 u}{\partial x^2}, \qquad x \in [0, 2\pi]
```

A Fourier neural operator learns the map from the initial condition to the solution at a fixed later time:

```math
\mathcal{G}: u(\cdot, 0) \mapsto u(\cdot, T), \qquad T = 1
```

It learns a map between functions rather than between points, so a model trained on a 64 point grid can be evaluated on a 256 point grid without retraining. Burgers is nonlinear and has an exact solution, so the training data and the error measurement need no numerical time stepping.

---

## Repository Structure

```
p05_fno_burgers/
├── fft.jl          — Own FFT, spectral transforms and their gradient rules
├── data.jl         — Cole-Hopf solution, initial conditions, splits and scaling
├── model.jl        — Lifting, Fourier layers, projection, loss and checkpoints
├── train.jl        — Training loop (entry point)
├── experiments.jl  — Resolution test, k_max sweep and figures (entry point)
├── tests.jl        — Checks on each component
└── figs/           — Saved figures and result summary
```

---

## Method

### Data

The Cole-Hopf transform turns Burgers into the heat equation, which is solved exactly one Fourier mode at a time:

```math
\phi(x, 0) = \exp\left(-\frac{1}{2\nu}\int_0^x u(s, 0)\,ds\right), \qquad \frac{\partial \phi}{\partial t} = \nu\,\frac{\partial^2 \phi}{\partial x^2}, \qquad u = -\frac{2\nu}{\phi}\,\frac{\partial \phi}{\partial x}
```

Initial conditions are random Fourier series with no mean:

```math
u(x, 0) = \sum_{k=1}^{8} 2\,\mathrm{Re}\big(c_k e^{ikx}\big)
```

Each $`c_k`$ is a complex Gaussian divided by $`k`$, and every sample is rescaled so that $`\max |u(x,0)| = 1`$. The initial $`\phi`$ is sampled on 1024 points. The same continuous solution is then evaluated at 64 and 256 points, so no interpolation is involved.

Inputs and targets are each divided by one number, the root mean square over the training set. A single number keeps the scaling independent of the grid.

### Network

| Stage | Contents |
|-------|----------|
| Lifting | Pointwise linear map, 1 to 64 channels |
| Fourier layers (4) | Spectral convolution plus pointwise linear map |
| Projection | Pointwise linear map, 64 channels to 1 |

Each Fourier layer updates the channel values $`v`$ by

```math
v_{l+1} = \sigma\Big(W v_l + b + \mathcal{F}^{-1}\big(R_l \cdot \mathcal{F} v_l\big)\Big)
```

where $`R_l`$ holds one complex $`64 \times 64`$ matrix for each of the lowest $`k_{\max} = 16`$ modes (modes 0 to 15), and all other modes are set to zero. The activation $`\sigma`$ is GELU, with none on the last layer. The model has 541,121 parameters.

### Loss

The relative $`L_2`$ error, averaged over the batch:

```math
\mathcal{L} = \frac{1}{B} \sum_{b=1}^{B} \frac{\lVert \hat{u}_b - u_b \rVert_2}{\lVert u_b \rVert_2}
```

### Spectral Transforms

`fft.jl` implements a naive DFT, a recursive radix-2 FFT and an iterative radix-2 FFT that works on whole arrays. The two transforms used by the model have hand-derived gradient rules, and their backend can be switched between the library FFT and the iterative FFT written here. The results below use the library backend (FFTW and CUFFT). The own backend is checked against it in the tests.

### Training Setup

| Setting | Value |
|---------|-------|
| Grid | 64 points |
| Samples | 800 train, 100 validation, 100 test |
| Batch | 20 |
| Optimizer | Adam |
| Learning rate | $`10^{-3}`$, halved every 100 epochs |
| Epochs | 500 |
| Saved model | Lowest validation loss |
| Seed | 1234 |
| Hardware | NVIDIA RTX 3070 Ti |

---

## Verification

All checks are in `tests.jl` and all pass.

| Check | Compares | Result |
|-------|----------|--------|
| Own FFT | DFT, recursive and iterative FFT vs reference transforms | Pass |
| Transform identities | Round trip, Parseval and adjoint | Pass |
| Transform gradients | Hand-derived rules vs finite differences, both backends | Relative error below $`10^{-6}`$ |
| Exact solution | Zero mean, maximum principle, 64 vs 256 point values | Pass |
| PDE residual | Generated solution in the Burgers equation | Below $`10^{-5}`$ of $`\max \lvert u_t \rvert`$ |
| Model gradients | Automatic differentiation vs finite differences | Relative error below $`10^{-6}`$ |
| Symmetry | Shifted input gives shifted output | Pass |
| Backends | Model output with own FFT vs library FFT | Difference below $`10^{-10}`$ |
| GPU | GPU vs CPU prediction | Difference below $`10^{-4}`$ |
| Overfit | Training loss on 10 samples | Below 0.05 |

---

## Results

### Test Error

Relative $`L_2`$ error over 100 unseen samples. The model was trained on 64 points only. The baseline predicts no change, $`u(x, T) = u(x, 0)`$.

| Grid | Mean | Median | Worst | Baseline mean |
|------|------|--------|-------|---------------|
| 64 points | `0.00112` | `0.00096` | `0.00277` | `0.818` |
| 256 points | `0.00112` | `0.00096` | `0.00277` | `0.818` |

![Example predictions](figs/examples.png)

![Error across the domain](figs/error_profile.png)

### Effect of k_max

Mean test error, with the standard deviation over 3 seeds. Each model was trained for 200 epochs, so these values are higher than the main result and should only be compared with each other.

| k_max | 64 points | 256 points |
|-------|-----------|------------|
| 4 | `0.01008 ± 0.00079` | `0.01008 ± 0.00079` |
| 8 | `0.00369 ± 0.00010` | `0.00369 ± 0.00010` |
| 12 | `0.00336 ± 0.00023` | `0.00336 ± 0.00023` |
| 16 | `0.00337 ± 0.00007` | `0.00337 ± 0.00007` |
| 24 | `0.00342 ± 0.00025` | `0.00342 ± 0.00025` |
| 32 | `0.00320 ± 0.00018` | `0.00320 ± 0.00018` |

![Error against k_max](figs/kmax_sweep.png)

- **The model transfers to a finer grid.** The error at 256 points matches the error at 64 points.
- **This is an easy resolution test.** The inputs contain only modes up to 8 and the solutions at $`T = 1`$ are smooth, so 64 points already resolve them.
- **Too few modes hurts.** Going from 4 to 8 modes cuts the error by about 2.7 times.
- **More modes add little.** From 12 to 32 the differences are within seed-to-seed variation, and 8 is only slightly worse.
- **No clear pattern in error across the domain.** The domain is periodic with no preferred position, so the bumps are likely sampling noise, but this was not tested.
- **No speed claim.** The exact solution is cheap to compute, and timings were not compared.
- **Limited repeats.** The main run uses one seed and the sweep uses 3.

**Next:** lower viscosity to sharpen the fronts, which would make the resolution test and the choice of k_max more demanding.

---

## Libraries

| Purpose | Library |
|---------|---------|
| Automatic differentiation | `Zygote` |
| Optimizer | `Optimisers` |
| Batched matrix multiply and GELU | `NNlib` |
| Library FFT | `FFTW` |
| GPU | `CUDA` |
| Random numbers, statistics, checkpoints, tests | `Random`, `Statistics`, `Serialization`, `LinearAlgebra`, `Test` (stdlib) |
| Visualization | `CairoMakie` |

The FFT, spectral gradient rules, exact solution, lifting, Fourier layers, projection, loss and training loop are implemented in this repository.

---

## How to Run

```bash
julia tests.jl
```

Runs the component checks. On the first run it also generates the dataset.

```bash
julia train.jl
```

Requires an NVIDIA GPU. Trains the model, prints the test error and saves a checkpoint.

```bash
julia experiments.jl
```

Loads the checkpoint, runs the resolution test and the k_max sweep (18 training runs), and saves the figures and `summary.txt` to `figs/`. Run it after training.
