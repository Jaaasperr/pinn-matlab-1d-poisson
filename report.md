# Technical Report: Physics-Informed Neural Network for the 1-D Poisson Boundary-Value Problem

---

## 1. Introduction

Physics-Informed Neural Networks (PINNs) are a class of machine learning models that embed physical laws directly into the training objective. Rather than learning from labelled solution data, a PINN is trained to minimise a loss function that penalises violations of a governing differential equation and its boundary or initial conditions. This approach makes PINNs particularly attractive for problems where labelled data is scarce or expensive to generate, while the governing equations are known.

The 1-D Poisson boundary-value problem considered here is a standard benchmark for PINN implementations. It is simple enough to be tractable and well-understood, yet it requires the network to learn a non-trivial smooth function and to correctly handle second-order spatial derivatives through automatic differentiation. Crucially, the exact analytical solution is known, which enables direct and unambiguous validation of the learned solution.

This report describes the implementation, the key corrections applied to ensure proper gradient flow, and the final results obtained.

---

## 2. Problem Formulation

The problem is to find a function `u : [0, 1] → ℝ` satisfying the second-order ordinary differential equation

```
u''(x) + π² sin(πx) = 0,   x ∈ (0, 1)
```

subject to homogeneous Dirichlet boundary conditions

```
u(0) = 0,   u(1) = 0.
```

The analytical solution is

```
u*(x) = sin(πx).
```

This can be verified directly: `u*''(x) = −π² sin(πx)`, so substitution gives `−π² sin(πx) + π² sin(πx) = 0`, and both boundary conditions are satisfied since `sin(0) = sin(π) = 0`.

The PDE residual at any point `x` is defined as

```
r(x) = u_θ''(x) + π² sin(πx),
```

where `u_θ` denotes the neural network approximation. At the true solution, `r(x) = 0` for all `x ∈ (0, 1)`.

---

## 3. PINN Methodology

The PINN approximates the unknown field `u(x)` with a parametric function `u_θ(x)`, where `θ` denotes the trainable network weights and biases. Training proceeds by minimising a composite loss function that enforces both the PDE and the boundary conditions, without requiring any pre-computed solution values.

**Collocation points.** A set of `N_col = 100` interior points is placed on a uniform grid over the open interval `(0, 1)`. These are the points at which the PDE residual is evaluated. Two additional boundary points at `x = 0` and `x = 1` enforce the Dirichlet conditions.

**Loss function.** The total loss is

```
L(θ) = λ_pde · L_pde(θ)  +  λ_bc · L_bc(θ),
```

where

```
L_pde(θ) = (1 / N_col) Σ_i  r(x_i)²
L_bc(θ)  = (1/2) [ u_θ(0)²  +  u_θ(1)² ].
```

`L_pde` is the mean squared PDE residual over the interior collocation points, and `L_bc` is the mean squared deviation from the zero boundary values. The weights `λ_pde = 1.0` and `λ_bc = 10.0` control the relative importance of the two terms. The larger BC weight keeps the solution anchored at the boundaries throughout training.

---

## 4. Network Architecture and Training Setup

**Architecture.** The network `u_θ(x)` is a fully connected multilayer perceptron (MLP). It takes the scalar coordinate `x` as input and produces a scalar output representing the predicted field value. The architecture consists of three hidden layers, each with 32 neurons and a hyperbolic tangent (tanh) activation function, followed by a single linear output neuron. This gives a total of 3 105 trainable parameters.

Tanh is used throughout because it is infinitely differentiable. This property is essential for computing the second spatial derivative `u_θ''(x)` via two consecutive automatic differentiation passes. Activations such as ReLU, which have a zero second derivative almost everywhere, are unsuitable for this task.

**Initialisation.** Weights are initialised using the Glorot (Xavier) uniform scheme, which is the MATLAB default for `fullyConnectedLayer`. This keeps activations in the near-linear regime early in training, reducing the risk of vanishing gradients through tanh.

**Training.** The model is trained using the Adam optimiser with a learning rate of `1e-3` and default momentum parameters (`β₁ = 0.9`, `β₂ = 0.999`). Training runs for 10 000 epochs. At each epoch, the loss and its gradients with respect to all trainable parameters are computed via MATLAB's `dlfeval` and `dlgradient`, and parameters are updated using `adamupdate`.

**Evaluation.** After training, the model is evaluated on a uniform grid of 500 points over `[0, 1]` using `predict`. Three error metrics are computed: relative L2 error, mean absolute error (MAE), and maximum absolute error.

---

## 5. Corrected Implementation Details

This version of the project corrects a critical bug in the computation of higher-order derivatives in `compute_loss.m`.

**The issue with higher-order automatic differentiation.** Computing `u_θ''(x)` requires two sequential calls to `dlgradient`: the first produces `u_θ'(x)`, and the second differentiates that result to obtain `u_θ''(x)`. For this chain to work correctly, each `dlgradient` call that feeds into a subsequent differentiation step must be invoked with the option `'EnableHigherDerivatives', true`. This flag instructs MATLAB to retain the full computational graph through the result, so that further differentiation remains possible.

Without this flag on the second call, MATLAB severs the graph at that point and treats `u_θ''(x)` as a numerical constant with respect to the network parameters. As a consequence, the gradient of `L_pde` with respect to `θ` is identically zero, and the PDE loss contributes nothing to the parameter updates.

**Consequence of the original bug.** With no PDE gradients flowing, the optimiser drove only the boundary condition loss to zero. The network converged to the trivial solution `u_θ(x) ≈ 0`, which satisfies `u(0) = u(1) = 0` exactly but not the PDE. The PDE loss stagnated at approximately 48.7, which equals `π⁴/2` — the value of `mean((π² sin(πx))²)` when `u_θ'' = 0` — and the relative L2 error was approximately 0.994.

**The fix.** Both `dlgradient` calls in `compute_loss.m` now include `'EnableHigherDerivatives', true`:

```matlab
u_x  = dlgradient(sum(u, 'all'),   xCol, 'EnableHigherDerivatives', true);
u_xx = dlgradient(sum(u_x, 'all'), xCol, 'EnableHigherDerivatives', true);
```

This restores the full gradient path `loss → u_xx → u_x → u → θ`, allowing the PDE residual to drive training correctly.

**Custom tanh layer.** The activation layer `TanhLayer.m` defines both a `forward()` method, used during training inside `dlfeval`, and a `predict()` method, used during inference. Defining `forward()` explicitly ensures clean integration with MATLAB's automatic differentiation pipeline. Since `tanh` is a natively supported operation on `dlarray`, the gradient through the activation is computed automatically without requiring a custom backward pass.

---

## 6. Experimental Results

The corrected model was trained for 10 000 Adam epochs starting from seed 42. The final metrics, evaluated on a 500-point uniform grid, are:

| Metric | Value |
|---|---|
| Relative L2 error | 4.394 × 10⁻⁴ |
| Mean absolute error | 2.675 × 10⁻⁴ |
| Maximum absolute error | 4.825 × 10⁻⁴ |
| Training time | 119.6 s |

**Loss curve** (`loss_curve.png`). Both the total loss and the PDE loss decrease by several orders of magnitude over the course of training. The BC loss falls rapidly in the first few hundred epochs and remains very low thereafter. The loss curves show an overall stable downward trend during training.

**Solution comparison** (`solution_comparison.png`). The predicted solution `u_θ(x)` overlaps the exact solution `sin(πx)` visually across the entire domain. The two curves are indistinguishable at the scale of the plot, and the error annotations confirm a relative L2 error below 0.05%.

**Absolute error** (`absolute_error.png`). The pointwise error `|u_θ(x) − u*(x)|` is essentially zero at both boundaries `x = 0` and `x = 1`, confirming that the BC penalty term enforces the Dirichlet conditions effectively. The interior error is smooth, reaching a maximum of approximately 4.8 × 10⁻⁴.

---

## 7. Discussion

The results demonstrate that the corrected PINN implementation successfully learns the solution to the 1-D Poisson problem. A relative L2 error below 0.05% and a maximum pointwise error below 5 × 10⁻⁴ indicate accurate recovery of the analytical solution across the full domain.

The near-zero boundary errors confirm that the BC loss, weighted at `λ_bc = 10`, is sufficient to enforce the homogeneous Dirichlet conditions throughout training. The smooth interior error profile is consistent with the expected behaviour of a well-trained PINN on a smooth, single-frequency target function: the network captures the global shape of the solution accurately, with small residual errors concentrated in the interior.

The convergence of both the PDE and BC losses over 10 000 epochs, together with the diagnostic output showing `u_θ(0.5)` approaching 1.0 during training, confirm that the gradient flow through the second derivative is working as intended after the `EnableHigherDerivatives` fix. This confirms that the corrected implementation works as intended.

---

## 8. Limitations and Possible Improvements

While the implementation achieves high accuracy on this benchmark, some limitations should still be noted.

First, the project was only tested on a simple one-dimensional problem with a smooth analytical solution. This is suitable for validating the corrected implementation, but it does not show how the method would perform on more difficult PDEs or higher-dimensional problems.

Second, the collocation points were chosen on a fixed uniform grid and were not updated during training. For more complex problems, this strategy may be less effective, especially in regions where the solution changes rapidly.

Finally, this work did not compare different network architectures or optimisation strategies. Only one network configuration and one training setup were used, so it is unclear whether alternative designs could achieve faster convergence or even better accuracy.

---

## 9. Conclusion

This report has presented a corrected MATLAB implementation of a Physics-Informed Neural Network for the 1-D Poisson boundary-value problem. The main improvement in this version is the correction of the higher-order derivative handling in `compute_loss.m`, where the absence of `'EnableHigherDerivatives', true` on the second `dlgradient` call caused the PDE loss to contribute zero parameter gradients, leading the network to collapse to the trivial zero solution. After correction, the model trains successfully and achieves a relative L2 error of 4.4 × 10⁻⁴ and a maximum pointwise error of 4.8 × 10⁻⁴ on a 500-point evaluation grid, closely recovering the analytical solution `u*(x) = sin(πx)` across the entire domain.
