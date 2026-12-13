"""Differential correction of planar L1 Lyapunov orbits."""

import numpy as np
import matplotlib.pyplot as plt

from planar import MU_EM, TOL, equations, integrate, jacobi
from equilibrium_analysis import initial_guess
from plotting import INK, MUTED, BLUE, GREEN, CORAL, FIG_DIR, DATA_DIR
from plotting import prepare_output, save_figure, style_axis


def half_period_corrector(u0, T, mu=MU_EM):
    """Hold x0 fixed and adjust vy0 to enforce vx = 0 at the next upward crossing."""
    # Only vy0 is adjusted; x0, y0 = 0 and vx0 = 0 remain fixed.
    u0 = u0.copy()
    history = []
    print("\nSymmetric half-period corrector")
    print(f"{'Iteration':>10s} {'ydot0':>16s} {'tau':>16s} {'xdot(tau)':>16s}")
    for i in range(20):
        # Shoot to the first upward crossing; its time tau changes with vy0.
        sol = integrate(u0, 2 * T, mu, section=True)
        tau = sol.t[-1]
        u = sol.y[:4, -1]
        phi = sol.y[4:, -1].reshape(4, 4)
        # A perpendicular crossing requires vx(tau) = 0.
        residual = u[2]
        history.append([i, u0[3], tau, residual])
        print(f"{i:10d} {u0[3]:16.10f} {tau:16.10f} {residual:16.6e}")
        # Two perpendicular crossings imply a symmetric periodic orbit with T = 2*tau.
        if abs(residual) < TOL:
            return u0, 2 * tau, np.array(history)
        # Newton update: d(vx at crossing)/d(vy0) = Phi34 - (xddot/vy)*Phi24.
        # The second term accounts for the change in crossing time.
        # Phi34 and Phi24 use one-based notation; Python indices are [2, 3] and [1, 3].
        xddot = equations(tau, u, mu)[2]
        u0[3] -= residual / (phi[2, 3] - xddot / u[3] * phi[1, 3])
    raise RuntimeError("Half-period corrector did not converge")


def verify_orbit(u0, T, equilibrium, e, omega, a, mu=MU_EM):
    t = np.linspace(0, T, 2000)
    sol = integrate(u0, T, mu, t_eval=t)
    # The STM evaluated over one full period is the monodromy matrix.
    M = sol.y[4:, -1].reshape(4, 4)
    values = np.linalg.eigvals(M)
    closure = np.linalg.norm(sol.y[:4, -1] - u0)
    # Remove the two unit eigenvalues from the planar trace to obtain the stability index.
    nu = (np.trace(M) - 2) / 2
    print(f"\nConverged u0 = {u0}")
    print(f"T = {T:.12f} ({T * 4.342:.6f} days), C = {jacobi(u0, mu):.12f}")
    print(f"Full-period closure error: {closure:.6e}")
    print(
        f"Max Jacobi drift: {np.max(np.abs(jacobi(sol.y[:4], mu) - jacobi(u0, mu))):.6e}"
    )
    print(f"Monodromy matrix:\n{M}")
    print(f"det M = {np.linalg.det(M):.12f}")
    print(f"Eigenvalues: {values}")
    print(f"Stability index = {nu:.9f}")
    print(f"Unstable growth rate = {np.log(np.max(np.abs(values))) / T:.9f}")
    np.savez(
        DATA_DIR / "corrected_lyapunov_orbit.npz",
        u0=u0,
        T=T,
        C=jacobi(u0, mu),
        M=M,
        eigenvalues=values,
        nu=nu,
    )

    # Compare the corrected orbit with one complete cycle of the original linear ellipse.
    linear = equilibrium[:, None] + a * np.real(
        e[:, None] * np.exp(1j * np.linspace(0, 2 * np.pi, len(t)))
    )

    fig, ax = plt.subplots(figsize=(8.2, 8.6))
    fig.subplots_adjust(left=0.14, right=0.94, top=0.88, bottom=0.19)
    ax.plot(
        linear[0], linear[1], color=BLUE, ls="--", lw=2.2, label="Linear center mode"
    )
    ax.plot(sol.y[0], sol.y[1], color=GREEN, lw=2, label="Corrected Lyapunov orbit")
    ax.scatter(*equilibrium[:2], marker="+", color=CORAL, s=80, zorder=8, label="L1")
    ax.scatter(*u0[:2], color=INK, s=35, zorder=9, label="Initial state")

    x_all = np.r_[linear[0], sol.y[0], equilibrium[0], u0[0]]
    y_all = np.r_[linear[1], sol.y[1], equilibrium[1], u0[1]]
    x_center = 0.5 * (x_all.min() + x_all.max())
    y_center = 0.5 * (y_all.min() + y_all.max())
    half_span = 0.62 * max(np.ptp(x_all), np.ptp(y_all))
    style_axis(
        ax,
        (x_center - half_span, x_center + half_span),
        (y_center - half_span, y_center + half_span),
        "x (nondimensional)",
        "y (nondimensional)",
    )
    ax.set_box_aspect(1)

    fig.suptitle("Earth-Moon: Corrected L1 Lyapunov orbit")
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=2,
        bbox_to_anchor=(0.5, 0.035),
        frameon=False,
    )
    save_figure(fig, "orbit_correction/Earth-Moon_L1_corrected_orbit.png")


def full_period_corrector(u0, T, method, mu=MU_EM):
    """Solve the full-period closure equations using method B or C."""
    # Full-period shooting uses the four initial state components and the period as unknowns.
    q = np.r_[u0, T].astype(float)
    x_fixed = q[0]
    history = []
    status = "Iteration limit reached"
    # Reject the trivial zero-period solution.
    for i in range(20):
        if not np.all(np.isfinite(q)) or q[4] <= 0 or q[4] > 20:
            status = "Invalid period or iterate"
            break
        try:
            sol = integrate(q[:4], q[4], mu)
        except RuntimeError as exc:
            status = str(exc)
            break
        u = sol.y[:4, -1]
        phi = sol.y[4:, -1].reshape(4, 4)
        # Periodicity requires the propagated state to equal the initial state.
        F = u - q[:4]
        # Append the phase condition y0 = 0 and family condition x0 = x_fixed.
        G = np.r_[F, q[1], q[0] - x_fixed]
        # Differentiate closure with respect to u0 and T: [Phi(T) - I, f(u(T))].
        DG = np.vstack(
            (
                np.column_stack((phi - np.eye(4), equations(q[4], u, mu))),
                [0, 1, 0, 0, 0],
                [1, 0, 0, 0, 0],
            )
        )
        # Method C drops the vy closure equation to form a square system.
        if method == "C":
            G = np.delete(G, 3)
            DG = np.delete(DG, 3, axis=0)
        residual = np.linalg.norm(G)
        closure = np.linalg.norm(F)
        history.append([i, *q, residual, closure])
        print(f"{i:3d} {q[3]:16.9f} {q[4]:16.9f} {residual:14.6e} {closure:14.6e}")
        if q[4] < 1e-6:
            status = "Spurious zero-period solution"
            break
        # Even when a closure equation is dropped, verify the full state residual.
        if residual < TOL:
            status = (
                "Converged" if closure < 1e-10 else "Dropped equation not satisfied"
            )
            break
        try:
            # Method B retains all equations and solves the Newton step in least squares.
            if method == "B":
                delta = np.linalg.lstsq(DG, -G, rcond=None)[0]
            else:
                delta = np.linalg.solve(DG, -G)
        except np.linalg.LinAlgError:
            status = "Singular Jacobian"
            break
        if i < 19:
            q += delta
    print(f"{status}: u0 = {q[:4]}, T = {q[4]:.12f}, C = {jacobi(q[:4], mu):.9f}")
    return q, np.array(history), status


def compare_full_period_correctors(u0, T, guess, T_guess):
    # Compare both full-period methods from a nearby solution and two linear guesses.
    perturbed = u0.copy()
    perturbed[3] += 1e-5
    small, T_small, *_ = initial_guess(0.001, MU_EM)
    small_corrected, T_small_corrected, _ = half_period_corrector(small, T_small)
    cases = [
        ("Perturbed corrected orbit", perturbed, T + 1e-3, u0, T),
        ("Linear guess (a = 0.01)", guess, T_guess, u0, T),
        (
            "Linear guess (a = 0.001)",
            small,
            T_small,
            small_corrected,
            T_small_corrected,
        ),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 6.6))
    fig.subplots_adjust(left=0.07, right=0.97, top=0.88, bottom=0.20, wspace=0.32)
    rows = ["Case,Method,Iteration,x0,y0,xdot0,ydot0,T,Residual,FullClosure,Status"]
    marker = {"B": "o", "C": "s"}
    shift = {"B": -0.045, "C": 0.045}

    for j, (ax, (label, start, period, target, target_T)) in enumerate(
        zip(axes, cases), start=1
    ):
        max_iter = 0
        for method, color in (("B", BLUE), ("C", GREEN)):
            print(f"\n{label} / Corrector {method}")
            print(
                f"{'i':>3s} {'ydot0':>16s} {'T':>16s} {'Residual':>14s} {'Full closure':>14s}"
            )
            q, history, status = full_period_corrector(start, period, method)
            if status == "Converged":
                print(
                    f"Difference from half-period orbit: {np.linalg.norm(q - np.r_[target, target_T]):.6e}"
                )
            if len(history):
                x_plot = history[:, 0] + shift[method]
                y_plot = np.maximum(history[:, 6], 1e-17)
                max_iter = max(max_iter, int(history[-1, 0]))
                ax.semilogy(
                    x_plot,
                    y_plot,
                    color=color,
                    marker=marker[method],
                    ms=4,
                    lw=1.7,
                    label=f"{method}: {status}",
                )
                if len(history) == 1 and status != "Converged":
                    ax.annotate(
                        "next iterate invalid",
                        xy=(x_plot[0], y_plot[0]),
                        xytext=(8, 10 if method == "B" else -14),
                        textcoords="offset points",
                        fontsize=7.5,
                        color=color,
                    )
            for row in history:
                rows.append(
                    f"{j},{method}," + ",".join(f"{v:.16g}" for v in row) + f",{status}"
                )
        ax.axhline(TOL, color=MUTED, ls="--", lw=1.2)
        ax.set(xlabel="Iteration", ylabel="Residual norm")
        ax.set_xlim(-0.35, max(1.1, max_iter + 0.35))
        ax.set_title(label, fontsize=11)
        ax.grid(True, alpha=0.3)
        ax.legend(loc="best", fontsize=8)
    fig.suptitle("Single shooting: Convergence histories")
    save_figure(fig, "orbit_correction/Full_period_corrector_convergence.png")
    (DATA_DIR / "full_period_history.csv").write_text("\n".join(rows) + "\n")


def main():
    prepare_output()
    a = 0.01
    guess, T_guess, equilibrium, e, omega = initial_guess(a, MU_EM)
    # Reuse the saved linear initial conditions if the equilibrium analysis has already run.
    saved = DATA_DIR / "lyapunov_initial_guess.npz"
    if saved.exists():
        with np.load(saved) as data:
            guess, T_guess = data["u0"], float(data["T"])
    sol = integrate(guess, 2 * T_guess, section=True)
    print(f"First upward crossing: tau = {sol.t[-1]:.9f}, xdot = {sol.y[2, -1]:.9f}")
    u0, T, history = half_period_corrector(guess, T_guess)
    np.savetxt(
        DATA_DIR / "half_period_history.csv",
        history,
        delimiter=",",
        header="Iteration,ydot0,tau,xdot_tau",
        comments="",
    )
    verify_orbit(u0, T, equilibrium, e, omega, a)
    compare_full_period_correctors(u0, T, guess, T_guess)
    print(f"\nFigures saved to: {FIG_DIR / 'orbit_correction'}")


if __name__ == "__main__":
    main()
