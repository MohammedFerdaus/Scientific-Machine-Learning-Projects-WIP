# Project 06 — PI-GNN for 2D Heat Conduction

Part of the SciML Foundations series — a structured sequence of scientific machine learning projects in Julia.

**Series:** Phase 1 Foundations (Projects 1–7)
1. PINN — Harmonic Oscillator
2. NODE — Lotka-Volterra Neural ODE
3. DeepONet — Anti-derivative Operator
4. PINN — 1D Wave Equation
5. FNO — 1D Burgers Equation
6. PI-GNN — 2D Heat Conduction ← you are here
7. DeepONet — ODE Solution Operator

---

## The Problem

Transient heat conduction in a square plate with variable conductivity $`k`$, a heat source $`q`$ and edges held at zero (density times heat capacity set to 1):

```math
\frac{\partial T}{\partial t} = \nabla \cdot \big(k(x,y)\,\nabla T\big) + q(x,y), \qquad T\big|_{\partial\Omega} = 0
```

A graph neural network learns to advance the temperature by one time step on an irregular triangle mesh. It is trained on the physics residual alone, with no solution data. A finite element solver is used only to measure error.

The problem plays to both halves of the model. The graph network handles unstructured meshes and applies to meshes it has not seen, and the physics loss removes the need for training data.

---

## Repository Structure

```
p06_pignn/
├── mesh.jl          — Jittered triangle mesh and boundary flags
├── solver.jl        — Finite element assembly and implicit reference solver
├── graph.jl         — Graph construction, node and edge features, batching
├── model.jl         — Encoders, message passing and flux decoder
├── train.jl         — Problem sampling, residual loss and training loop
├── run_training.jl  — GPU training, evaluation and figures (entry point)
├── evaluate.jl      — Rollout statistics over unseen problems from the saved model
├── tests.jl         — Checks on each component
└── figs/            — Saved figures
```

---

## Method

### Discretization

Linear triangle elements with a lumped capacity give the system

```math
\mathbf{C}\,\frac{d\mathbf{T}}{dt} + \mathbf{K}\,\mathbf{T} = \mathbf{Q}
```

For a triangle with area $`A`$, conductivity $`k_e`$ and counterclockwise vertices $`(1,2,3)`$, the element matrix is

```math
K^{e}_{ab} = \frac{k_e}{4A}\,\big(\beta_a \beta_b + \gamma_a \gamma_b\big), \qquad \beta_1 = y_2 - y_3, \quad \gamma_1 = x_3 - x_2
```

with the other indices following cyclically. Each vertex receives $`A/3`$ of capacity and $`qA/3`$ of source.

Mesh nodes become graph nodes, and each mesh edge carries a conductance $`G_{ij} = -K_{ij}`$.

### Physics Residual

One backward Euler step must satisfy, at every free node $`i`$,

```math
r_i = C_i\,\frac{T_i^{n+1} - T_i^{n}}{\Delta t} - \sum_{j} G_{ij}\,\big(T_j^{n+1} - T_i^{n+1}\big) - Q_i = 0
```

The loss divides each residual by the diagonal of the step matrix, which puts it in temperature units so that large and small cells count fairly:

```math
\mathcal{L} = \frac{1}{N_{\mathrm{free}}} \sum_{i \in \mathrm{free}} \left( \frac{r_i}{C_i/\Delta t + \sum_j G_{ij}} \right)^{2}
```

### Network

| Features | Contents |
|----------|----------|
| Node (4) | $`T_i^n`$, $`C_i/h^2`$, $`\Delta t\,Q_i/C_i`$, boundary flag |
| Edge (4) | $`G_{ij}`$, $`\Delta x_{ij}/h`$, $`\Delta y_{ij}/h`$, $`T_j^n - T_i^n`$ |

Node and edge encoders lift these to 32 dimensions. Four message passing layers then update the node states:

```math
\begin{aligned}
m_{ij} &= \phi_m\big(h_i, h_j, e_{ij}\big) \\
h_i' &= h_i + \phi_u\Big(h_i, \sum_j m_{ij}\Big)
\end{aligned}
```

Every $`\phi`$ is a two-layer MLP with a GELU activation.

### Flux Decoder

The network predicts a heat flux on each edge, not a temperature at each node:

```math
F_{ij} = \alpha\,\frac{G_{ij}}{2}\,\big[\psi(h_i, h_j, e_{ij}) - \psi(h_j, h_i, e_{ji})\big], \qquad \alpha = 0.05
```

```math
T_i^{n+1} = T_i^{n} + \frac{\Delta t}{C_i}\Big(\sum_j F_{ij} + Q_i\Big)
```

By construction $`F_{ij} = -F_{ji}`$, so interior heat exchange conserves energy exactly, up to rounding. The factor $`\alpha`$ keeps early flux predictions small, which made training noticeably faster.

### Training Setup

| Setting | Value |
|---------|-------|
| Mesh | $`16 \times 16`$ jittered nodes, 450 triangles |
| Time step | $`\Delta t = 2h^2`$ with $`h = 1/15`$ |
| Conductivity | Background with three circular patches, $`0.2`$ to $`1.0`$ |
| Source | One circular hot spot of strength 10 |
| Initial fields | Random sine series, 4 modes per direction |
| Problems | 64, batch of 16 |
| Optimizer | Adam, gradients clipped to $`[-1, 1]`$ |
| Learning rate | $`3 \times 10^{-3}`$, halved at 50% and 75% |
| Iterations | 10,000 |
| Hardware | NVIDIA RTX 3070 Ti, about 60 iterations per second |

For the first half of training every step starts from a fresh random field. In the second half the model mostly starts from its own previous predictions, so it learns on the states it will see during a rollout.

---

## Verification

The checks below are in `tests.jl`, except the GPU comparison, which `run_training.jl` runs before training.

| Check | Compares | Result |
|-------|----------|--------|
| Mesh | Node and triangle counts, orientation, total area | Pass |
| Assembly | $`\mathbf{K}`$ symmetric with zero row sums | Pass |
| Solver | Numerical vs analytical decaying sine mode | Relative error below 3% |
| Flux | $`F_{ij}`$ vs $`-F_{ji}`$ | Exact |
| Energy | Heat gained vs heat supplied, insulated plate | Within $`10^{-4}`$ |
| Batching | Batched vs single graph prediction | Pass |
| Residual | Loss of the solver's own answer | Below $`10^{-10}`$ |
| GPU | GPU vs CPU prediction | Pass |

---

## Results

### One Step

Error is the miss divided by how much the field changes in that step, averaged over 16 unseen problems. A value of 1 is no better than predicting no change.

| Model | Error |
|-------|-------|
| Untrained | `0.988` |
| Trained | `0.056` |

### Rollout

Relative $`L_2`$ error against the solver over 16 unseen problems per size. The larger domain was not used in training. It keeps the same node spacing and time step and uses 8 modes per direction.

| Step | Unit domain median | Unit domain best / worst | 2x domain median | 2x domain best / worst |
|------|--------------------|--------------------------|------------------|------------------------|
| 1 | `0.020` | `0.007` / `0.042` | `0.012` | `0.004` / `0.029` |
| 10 | `0.102` | `0.017` / `0.198` | `0.063` | `0.009` / `0.148` |
| 20 | `0.092` | `0.023` / `0.430` | `0.103` | `0.017` / `0.150` |
| 30 | `0.088` | `0.012` / `0.276` | `0.124` | `0.027` / `0.177` |

- **The model transfers to a larger mesh.** It runs on a domain twice as wide without retraining and stays stable for 30 steps.
- **Errors vary a lot between problems.** The worst case at step 20 is 0.43 against a median of 0.09.
- **Errors are smooth and large-scale.** The example rollouts mostly run too hot. A likely cause is that a local residual penalizes such errors weakly, but this was not tested.
- **The loss drop at iteration 5,000 is not a like-for-like gain.** It coincides with the switch to rollout states and a lower learning rate.
- **The size comparison is not perfectly matched.** Material patches and the hot spot scale with the domain.
- **No speed claim.** The problem is linear and small, so a direct solver is the practical choice, and timings were not compared.
- **One seed, no hyperparameter study.**

![Median rollout error](figs/rollout_error_mean.png)

![Training loss](figs/loss.png)

![Rollout on a unit domain problem](figs/fields.png)

![Rollout on a larger domain problem](figs/fields_large.png)

![Conductivity and source of the unit domain example](figs/material.png)

![Rollout error for the two example problems](figs/rollout_error.png)

**Next:** more message passing layers or a multiscale graph to move information further per step, a nonlinear radiative boundary condition, and repeat runs over several seeds.

---

## Libraries

| Purpose | Library |
|---------|---------|
| Automatic differentiation | `Zygote` |
| Optimizer | `Optimisers` |
| Gather, scatter and GELU | `NNlib` |
| GPU | `CUDA`, `Adapt` |
| Sparse solver, sampling, checkpoints | `SparseArrays`, `LinearAlgebra`, `Random`, `Statistics`, `Serialization` (stdlib) |
| Visualization | `CairoMakie` |

The mesh, finite element assembly, graph construction, message passing, flux decoder, residual loss and training loop are implemented in this repository.

---

## How to Run

```bash
julia tests.jl
```

Runs the component checks on the CPU.

```bash
julia run_training.jl
```

Requires an NVIDIA GPU. Trains the model, prints the one step error before and after, saves the figures to `figs/` and writes the model to `results/`.

```bash
julia evaluate.jl
```

Loads `results/model.jls`, prints the rollout statistics and saves `figs/rollout_error_mean.png`. Run it after training.

All three use Julia 1.12.
