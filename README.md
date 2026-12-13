# CR3BP Orbital Dynamics

Numerical analysis of the circular restricted three-body problem (CR3BP), with an emphasis on Earth-Moon libration-point dynamics, periodic orbit design, and invariant manifolds. The project also compares Earth-Moon and Sun-Earth zero-velocity curves and equilibrium properties.

The calculations use nondimensional, barycentric rotating coordinates. The primary separation, total mass, and angular rate are normalized to one. Planar states are ordered as `(x, y, vx, vy)` and spatial states as `(x, y, z, vx, vy, vz)`.

## Results

![Earth-Moon L1 Lyapunov family](figures/orbit_continuation/Lyapunov_family.png)

![Stable and unstable invariant manifolds](figures/invariant_manifolds/Lyapunov_manifold_tubes.png)

| Analysis | Result |
| --- | --- |
| Earth-Moon L1 position | x = 0.836915129 |
| Corrected Lyapunov orbit period | 2.70923371 nondimensional time units |
| Corrected orbit state closure error | 1.76 × 10⁻¹³ |
| Half-period continuation | 30 periodic orbits |
| Multiple-shooting continuation | 23 periodic orbits |
| Manifold sampling | 120 trajectories per branch |

The full-period closure error is the Euclidean norm of the difference between the initial and final planar states. The two continuation methods use different arclength coordinates and step sizes, so their sampled orbit counts differ.

## Numerical methods

- **Zero-velocity curves:** Jacobi integral, collinear equilibrium root finding, Hill-radius scaling, and a lunar Poincaré section using upward crossings of y = 0.
- **Equilibrium analysis:** linearization, eigenvalues and eigenvectors, and a center-mode initial guess for an L1 planar Lyapunov orbit.
- **Orbit correction:** state transition matrix (STM) propagation, symmetric half-period differential correction, and comparison of full-period Newton correctors. Method B uses least squares; method C uses a reduced square system.
- **Orbit continuation:** pseudo-arclength predictor-corrector continuation, using both half-period shooting and four-arc multiple shooting.
- **Invariant manifolds:** planar and vertical stability indices from the monodromy matrix, interpolation of candidate bifurcations, eigenvector transport with the STM, forward/backward propagation of manifold branches, and a numerical symmetric homoclinic excursion.

The dynamics and variational equations are integrated with SciPy's DOP853 solver using relative and absolute tolerances of 10⁻¹². The continuation correctors use a residual tolerance of 10⁻¹¹. The bifurcation locations are interpolated from the sampled family rather than refined with a dedicated bifurcation solver. The homoclinic excursion is a finite numerical approximation generated from perturbed manifold trajectories and a symmetry-section intersection.

## Repository structure

| File | Purpose |
| --- | --- |
| `planar.py` | Planar equations of motion, Jacobian, equilibria, STM, Jacobi integral |
| `spatial.py` | Spatial equations of motion, Jacobian, STM, Jacobi integral |
| `zero_velocity.py` | Zero-velocity curves, Hill-scale detail, Poincaré section |
| `equilibrium_analysis.py` | Equilibrium stability and linear periodic-orbit guess |
| `orbit_correction.py` | Differential correction and monodromy analysis |
| `orbit_continuation.py` | Half-period and multiple-shooting continuation |
| `invariant_manifolds.py` | Family stability, manifold tubes, homoclinic excursion |
| `plotting.py` | Matplotlib style and shared output handling |
| `run_all.py` | Run the complete analysis |
| `tests/` | Numerical consistency checks |
| `figures/` | Generated plots, grouped by analysis script |
| `data/` | Eigenstructure, initial conditions, orbit families, convergence histories, stability data and manifold cuts |

## Running the project

Requires Python 3.10 or later and NumPy, SciPy, and Matplotlib. From the repository root, install the dependencies and run:

```bash
python -m pip install -r requirements.txt
python run_all.py
```

Figures and numerical outputs are saved to `figures/` and `data/`. Figures are grouped in five subfolders: `zero_velocity/`, `equilibrium_analysis/`, `orbit_correction/`, `orbit_continuation/`, and `invariant_manifolds/`. Existing files with the same names are replaced. Each analysis can also be run individually, for example:

```bash
python orbit_correction.py
python orbit_continuation.py
python invariant_manifolds.py
```

Downstream analyses use saved upstream results when available and recompute the necessary initial orbit or family if those files are missing. Run the complete analysis after changing model constants or numerical settings to refresh the saved data. The Poincaré section and manifold propagation are the more computationally intensive parts of the project.

To run the numerical checks:

```bash
python -m unittest discover -s tests
```

## Additional figures

[Zero-velocity curves](figures/zero_velocity/Earth-Moon_regimes.png) · [Sun-Earth Hill-scale geometry](figures/zero_velocity/Sun-Earth_zoom.png) · [Poincaré section](figures/zero_velocity/Earth-Moon_Poincare.png) · [Linear initial guess](figures/equilibrium_analysis/Earth-Moon_L1_initial_guess.png) · [Corrected orbit](figures/orbit_correction/Earth-Moon_L1_corrected_orbit.png) · [Continuation comparison](figures/orbit_continuation/Hodograph_comparison.png) · [Stability indices](figures/invariant_manifolds/Lyapunov_stability_indices.png) · [Homoclinic trajectory](figures/invariant_manifolds/Homoclinic_trajectory.png)
