"""Libration-point locations, linear stability, and Lyapunov initial conditions."""

import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

from planar import MU_EM, MU_SE, equations, libration_points, two_omega, jacobian
from plotting import INK, MUTED, BLUE, GREEN, CORAL, FIG_DIR, DATA_DIR
from plotting import prepare_output, save_figure, style_axis


def plot_locations():
    # Sample mass ratios logarithmically to resolve the small-mu Hill limit.
    mu = np.logspace(-6, np.log10(0.5), 200)
    x = np.array([libration_points(m)[:3, 0] for m in mu])
    # Normalize distances from the secondary to L1/L2 by the Hill radius.
    h = (mu / 3) ** (1 / 3)
    d1, d2 = (1 - mu - x[:, 0]) / h, (x[:, 1] - 1 + mu) / h

    fig, axes = plt.subplots(1, 2, figsize=(13.8, 6.6))
    fig.subplots_adjust(left=0.08, right=0.96, top=0.88, bottom=0.16, wspace=0.30)
    for i, color in enumerate((BLUE, GREEN, CORAL)):
        axes[0].semilogx(mu, x[:, i], color=color, label=rf"$L_{i+1}$")
    axes[0].set(xlabel=r"Mass parameter $\mu$", ylabel="x (nondimensional)")
    axes[0].set_title("Collinear equilibria")
    axes[0].legend(loc="center left")
    axes[1].semilogx(mu, d1, color=BLUE, label=r"$(1-\mu-x_{L_1})/h$")
    axes[1].semilogx(mu, d2, color=GREEN, label=r"$(x_{L_2}-1+\mu)/h$")
    axes[1].axhline(1, color=MUTED, ls="--", lw=1.2, label="Hill limit")
    axes[1].set(xlabel=r"Mass parameter $\mu$", ylabel="Distance / Hill radius")
    axes[1].set_title("Hill-radius scaling")
    axes[1].legend(loc="best")
    for ax in axes:
        ax.set_xlim(mu[0], mu[-1])
        ax.grid(True, alpha=0.3)
    fig.suptitle("Libration points: Mass-ratio dependence")
    save_figure(fig, "equilibrium_analysis/Libration_point_locations.png")
    print(f"L1 at mu = 0.5: {x[-1, 0]:.9f}")
    print(f"L3 endpoints: {x[0, 2]:.9f}, {x[-1, 2]:.9f}")
    print(f"Hill ratios at mu = 1e-6: {d1[0]:.9f}, {d2[0]:.9f}")
    print("L4, L5 = (1/2 - mu, +/- sqrt(3)/2)")


def eigenstructure(x, y, mu):
    # Linearized motion satisfies delta_u_dot = A*delta_u at the equilibrium.
    values, vectors = np.linalg.eig(jacobian(x, y, mu))
    return values, vectors


def direction(value, tol=1e-8):
    # Purely imaginary eigenvalues give oscillations; real eigenvalues give exponential modes.
    if abs(value.real) < tol:
        return "center"
    if abs(value.imag) < tol:
        return "unstable" if value.real > 0 else "stable"
    return "complex saddle"


def report_eigenstructure():
    rows = ["System,Point,Direction,Real,Imaginary,Classification"]
    data = {}
    vector_lines = [
        "Libration-point eigenstructure",
        "Eigenvectors in state order (delta x, delta y, delta xdot, delta ydot)",
        "Unit-norm eigenvectors; overall complex phase is arbitrary.",
    ]
    for name, mu in (("Earth-Moon", MU_EM), ("Sun-Earth", MU_SE)):
        print(f"\n{name}: eigenstructure")
        vector_lines.append(f"\n{name}: eigenstructure")
        for i, (x, y) in enumerate(libration_points(mu), start=1):
            values, vectors = eigenstructure(x, y, mu)
            directions = [direction(v) for v in values]
            # Classify the equilibrium using all four eigenvalues.
            kind = (
                "complex saddle"
                if "complex saddle" in directions
                else (
                    "saddle x center" if "unstable" in directions else "center x center"
                )
            )
            print(f"L{i}: {kind}")
            vector_lines.append(f"\nL{i}: {kind}")
            # NumPy stores eigenvectors by column; transpose to iterate through them.
            for value, label, vector in zip(values, directions, vectors.T):
                print(f"  {label:15s} {value.real:+.9f} {value.imag:+.9f}i")
                vector_lines.append(
                    f"  {label:15s} {value.real:+.9f} {value.imag:+.9f}i"
                )
                for component, entry in zip(("dx", "dy", "dxdot", "dydot"), vector):
                    line = f"    {component:6s} = {entry.real:+.9f} {entry.imag:+.9f}i"
                    print(line)
                    vector_lines.append(line)
                rows.append(
                    f"{name},L{i},{label},{value.real:.15g},{value.imag:.15g},{kind}"
                )
            data[f"{name}_L{i}_eigenvalues"] = values
            data[f"{name}_L{i}_eigenvectors"] = vectors
            # Verify A*v = lambda*v for each computed eigenpair.
            assert (
                np.max(np.abs(jacobian(x, y, mu) @ vectors - vectors * values)) < 1e-10
            )
    (DATA_DIR / "equilibrium_eigenvalues.csv").write_text("\n".join(rows) + "\n")
    # Save eigenpairs in a machine-readable format.
    np.savez(DATA_DIR / "equilibrium_eigenstructure.npz", **data)
    (DATA_DIR / "equilibrium_eigenvectors.txt").write_text(
        "\n".join(vector_lines) + "\n"
    )


def initial_guess(a=0.01, mu=MU_EM):
    """Initialize a planar Lyapunov orbit from the L1 center eigenmode."""
    x, y = libration_points(mu)[0]
    values, vectors = eigenstructure(x, y, mu)
    # Select the center eigenvalue +i*omega, not the real stable/unstable pair.
    index = np.flatnonzero((np.abs(values.real) < 1e-8) & (values.imag > 0))[0]
    omega = values[index].imag
    # Scale the complex eigenvector so its x component is real and equal to one.
    e = vectors[:, index] / vectors[0, index]
    equilibrium = np.array([x, y, 0, 0])
    # Offset L1 by amplitude a along the real part of the normalized center mode.
    u0 = equilibrium + a * e.real
    u0[1:3] = 0  # Exact symmetry; remove floating-point roundoff.
    # The imaginary eigenvalue determines the period of the linear oscillation.
    T = 2 * np.pi / omega
    return u0, T, equilibrium, e, omega


def plot_initial_guess():
    mu, a = MU_EM, 0.01
    u0, T, equilibrium, e, omega = initial_guess(a, mu)
    x = equilibrium[0]
    # Check the eigenvector-based initial state against the analytical planar ellipse.
    k = (omega**2 + jacobian(x, 0, mu)[2, 0]) / (2 * omega)
    assert np.allclose(u0, [x + a, 0, 0, -k * a * omega], atol=1e-13, rtol=0)
    t = np.linspace(0, T, 2000)
    # Evaluate the exact linear center-mode solution over one period.
    linear = equilibrium[:, None] + a * np.real(e[:, None] * np.exp(1j * omega * t))
    # Use the same initial state and linear period for a direct comparison.
    sol = solve_ivp(
        equations,
        (0, T),
        u0,
        args=(mu,),
        method="DOP853",
        rtol=1e-12,
        atol=1e-12,
        t_eval=t,
    )
    if not sol.success:
        raise RuntimeError(sol.message)
    jacobi = two_omega(sol.y[0], sol.y[1], mu) - sol.y[2] ** 2 - sol.y[3] ** 2
    # The nonlinear trajectory generally does not return to its starting state.
    closure = np.linalg.norm(sol.y[:, -1] - u0)
    # Save the initial conditions for the differential corrector.
    np.savez(DATA_DIR / "lyapunov_initial_guess.npz", u0=u0, T=T)
    print(f"\nEarth-Moon L1: omega_xx = {jacobian(x, 0, mu)[2, 0]:.9f}")
    print(f"omega = {omega:.9f}, k = {k:.9f}, T = {T:.9f}")
    print(f"Normalized center eigenvector: {e}")
    print(f"u0 = {u0}")
    print(
        f"Nonlinear position closure error: {np.linalg.norm(sol.y[:2, -1] - u0[:2]):.6e}"
    )
    print(f"Nonlinear state closure error: {closure:.6e}")
    print(f"Max Jacobi drift: {np.max(np.abs(jacobi - jacobi[0])):.3e}")

    fig, axes = plt.subplots(1, 2, figsize=(13.8, 7.4))
    fig.subplots_adjust(left=0.07, right=0.96, top=0.88, bottom=0.18, wspace=0.28)
    for ax in axes:
        ax.plot(
            linear[0],
            linear[1],
            color=BLUE,
            ls="--",
            lw=2.2,
            label="Linear center mode",
        )
        ax.plot(sol.y[0], sol.y[1], color=GREEN, lw=2, label="Full CR3BP")
        ax.scatter(x, 0, marker="+", color=CORAL, s=80, zorder=8, label="L1")
        ax.scatter(*u0[:2], color=INK, s=35, zorder=9, label="Initial state")
    axes[0].scatter(
        *sol.y[:2, -1],
        marker="X",
        color=GREEN,
        s=65,
        zorder=9,
        label="Nonlinear endpoint",
    )
    # Use the full trajectory in one panel and a fixed window around L1 in the other.
    xmin, xmax = min(sol.y[0].min(), x - a), max(sol.y[0].max(), x + a)
    ymin, ymax = min(sol.y[1].min(), -k * a), max(sol.y[1].max(), k * a)
    pad = 0.06 * max(xmax - xmin, ymax - ymin)
    style_axis(
        axes[0],
        (xmin - pad, xmax + pad),
        (ymin - pad, ymax + pad),
        "x (nondimensional)",
        "y (nondimensional)",
    )
    style_axis(
        axes[1],
        (x - 0.05, x + 0.05),
        (-0.05, 0.05),
        "x (nondimensional)",
        "y (nondimensional)",
    )
    axes[0].set_title("Full trajectory")
    axes[1].set_title("Near L1")
    fig.suptitle("Earth-Moon: Linear Lyapunov initial guess")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=5,
        bbox_to_anchor=(0.5, 0.035),
        frameon=False,
    )
    save_figure(fig, "equilibrium_analysis/Earth-Moon_L1_initial_guess.png")


def main():
    prepare_output()
    plot_locations()
    report_eigenstructure()
    plot_initial_guess()
    print(f"\nFigures saved to: {FIG_DIR / 'equilibrium_analysis'}")


if __name__ == "__main__":
    main()
