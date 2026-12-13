"""Lyapunov family continuation with half-period and multiple shooting."""

import numpy as np
import matplotlib.pyplot as plt

from planar import MU_EM
from spatial import PLANAR, VERTICAL, equations, integrate, jacobi
from equilibrium_analysis import initial_guess
from orbit_correction import half_period_corrector
from plotting import INK, MUTED, BLUE, GREEN, CORAL, FIG_DIR, DATA_DIR
from plotting import prepare_output, save_figure, style_axis

CORR_TOL = 1e-11
# Divide a periodic orbit into four equal-duration arcs for multiple shooting.
N_ARCS = 4


def spatial_state(v):
    # Embed the two free initial conditions (x0, vy0) in the spatial state.
    return np.array([v[0], 0.0, 0.0, 0.0, v[1], 0.0])


def starting_orbit():
    # Load the corrected planar orbit, or compute it if the data file is missing.
    saved = DATA_DIR / "corrected_lyapunov_orbit.npz"
    if saved.exists():
        with np.load(saved) as data:
            planar, T = data["u0"], float(data["T"])
    else:
        guess, T_guess, *_ = initial_guess()
        planar, T, _ = half_period_corrector(guess, T_guess)
    u0 = np.zeros(6)
    # The planar orbit has z = vz = 0; verify closure with the spatial equations.
    u0[PLANAR] = planar
    sol = integrate(u0, T)
    M = sol.y[6:, -1].reshape(6, 6)
    print("\nSpatial verification of initial corrected orbit")
    print("Closure error:", np.linalg.norm(sol.y[:6, -1] - u0))
    print("Planar eigenvalues:", np.linalg.eigvals(M[np.ix_(PLANAR, PLANAR)]))
    print("Vertical eigenvalues:", np.linalg.eigvals(M[np.ix_(VERTICAL, VERTICAL)]))
    print(
        "Off-diagonal block norm:",
        max(
            np.linalg.norm(M[np.ix_(PLANAR, VERTICAL)]),
            np.linalg.norm(M[np.ix_(VERTICAL, PLANAR)]),
        ),
    )
    return u0, T


def section(v, T):
    if v[1] >= 0:
        raise RuntimeError("Initial velocity must be downward")
    sol = integrate(spatial_state(v), 2 * T, section=True)
    tau = sol.t[-1]
    u = sol.y[:6, -1]
    phi = sol.y[6:, -1].reshape(6, 6)
    # Differentiate the perpendicular-crossing residual with respect to x0 and vy0,
    # including the variation in event time.
    J = phi[3, [0, 4]] - equations(tau, u)[3] / u[4] * phi[1, [0, 4]]
    return u[3], J, tau


def tangent(J, previous=None):
    """Find the null-space tangent, maintaining its orientation."""
    # The last right singular vector gives the unit null-space direction.
    _, _, Vh = np.linalg.svd(np.atleast_2d(J), full_matrices=True)
    q = Vh[-1]
    # Initially increase x0; thereafter keep the tangent aligned with the previous step.
    if (q[0] if previous is None else q @ previous) < 0:
        q = -q
    return q


def half_correct(v, T, direction, ds):
    """Correct the predictor using section closure and an arclength constraint."""
    # Predict along the family tangent by arclength ds.
    trial = v + ds * direction
    for i in range(12):
        g, J, tau = section(trial, T)
        # Enforce both perpendicular crossing and the pseudo-arclength constraint.
        G = np.array([g, direction @ (trial - v) - ds])
        if np.max(np.abs(G)) < CORR_TOL:
            return trial, 2 * tau, i
        # Solve the two-by-two Newton system for the next iterate.
        trial += np.linalg.solve(np.vstack((J, direction)), -G)
    raise RuntimeError("Half-period correction failed")


def orbit_record(u0, T):
    # Propagate the corrected orbit for a full period and store the terminal STM.
    sol = integrate(u0, T, t_eval=np.linspace(0, T, 801))
    return dict(
        u0=u0.copy(),
        T=T,
        C=jacobi(u0),
        M=sol.y[6:, -1].reshape(6, 6),
        orbit=sol.y[:6].T,
        closure=np.linalg.norm(sol.y[:6, -1] - u0),
    )


def moon_distance(record):
    return np.min(np.linalg.norm(record["orbit"][:, :3] - [1 - MU_EM, 0, 0], axis=1))


def valid_family(record, previous, xL1):
    # Check one revolution about L1, period continuity, closure, and increasing x0.
    xy = record["orbit"][:, :2] - [xL1, 0]
    angles = np.unwrap(np.arctan2(xy[:, 1], xy[:, 0]))
    return (
        1.9 * np.pi < abs(angles[-1] - angles[0]) < 2.1 * np.pi
        and abs(record["T"] / previous["T"] - 1) < 0.20
        and record["closure"] < 1e-7
        and record["u0"][0] > previous["u0"][0]
    )


def report(k, r, ds, it):
    print(
        f"{k:3d} {r['u0'][0]:.9f} {r['u0'][4]:+.9f} {r['T']:.8f} {r['C']:.8f} {ds:.5f} {it:3d} {r['closure']:.2e}"
    )


def continue_half(u0, T, xL1):
    records = [orbit_record(u0, T)]
    v = u0[[0, 4]].copy()
    previous = None
    # Set initial, maximum and minimum arclength steps for adaptive continuation.
    ds, cap, floor = 0.02, 0.025, 1e-6
    print(
        "\nHalf-period continuation\n  k      x0           ydot0          T          C         ds    it    closure"
    )
    report(0, records[0], 0, 0)
    for k in range(1, 151):
        _, J, _ = section(v, T)
        direction = tangent(J, previous)
        while ds >= floor:
            try:
                trial, T_new, it = half_correct(v, T, direction, ds)
                r = orbit_record(spatial_state(trial), T_new)
                if it > 7 or not valid_family(r, records[-1], xL1):
                    raise RuntimeError("Retry smaller step")
            except (RuntimeError, ValueError, np.linalg.LinAlgError):
                # Reduce the step after a failed correction or a suspected jump to another family.
                ds *= 0.5
                continue
            break
        else:
            print("Step floor reached")
            break
        records.append(r)
        report(k, r, ds, it)
        v, T, previous = trial, T_new, direction
        if v[0] > 0.95 or moon_distance(r) < 0.0045:
            break
        # Increase the step when Newton correction converges quickly.
        if it <= 3:
            ds = min(1.5 * ds, cap)
    return records


def arc_system(U):
    """Assemble periodic arc-matching residuals and their Jacobian."""
    T = U[-1]
    if not np.all(np.isfinite(U)) or T <= 0 or T > 20:
        raise RuntimeError("Invalid multiple-shooting iterate")
    # Unknowns are the initial state of each arc and the total period T.
    states = U[:-1].reshape(N_ARCS, 6)
    F = np.zeros(6 * N_ARCS + 1)
    DF = np.zeros((6 * N_ARCS + 1, 6 * N_ARCS + 1))
    for j in range(N_ARCS):
        # Match each arc endpoint to the next initial state, wrapping the final arc to the first.
        k = (j + 1) % N_ARCS
        row = slice(6 * j, 6 * j + 6)
        nxt = slice(6 * k, 6 * k + 6)
        sol = integrate(states[j], T / N_ARCS)
        end = sol.y[:6, -1]
        # Continuity residual and its derivatives with respect to the adjacent states and T.
        F[row] = end - states[k]
        DF[row, row] += sol.y[6:, -1].reshape(6, 6)
        DF[row, nxt] -= np.eye(6)
        # Arc duration is T/N_ARCS, so the time derivative is divided by N_ARCS.
        DF[row, -1] = equations(T / N_ARCS, end) / N_ARCS
    # Fix the orbital phase using the first arc's initial y coordinate.
    F[-1] = states[0, 1]
    DF[-1, 1] = 1
    return F, DF


def multiple_correct(U, direction, ds):
    trial = U + ds * direction
    for i in range(12):
        F, DF = arc_system(trial)
        # Append the arclength constraint and use least squares for the overdetermined system.
        F = np.r_[F, direction @ (trial - U) - ds]
        DF = np.vstack((DF, direction))
        if np.linalg.norm(F) < CORR_TOL:
            return trial, i
        trial += np.linalg.lstsq(DF, -F, rcond=None)[0]
    raise RuntimeError("Multiple-shooting correction failed")


def multiple_record(U):
    states, T = U[:-1].reshape(N_ARCS, 6), U[-1]
    M = np.eye(6)
    arcs, errors = [], []
    for j, state in enumerate(states):
        sol = integrate(state, T / N_ARCS, t_eval=np.linspace(0, T / N_ARCS, 201))
        # Compose the individual arc STMs in propagation order to obtain the full monodromy matrix.
        M = sol.y[6:, -1].reshape(6, 6) @ M
        arcs.append(sol.y[:6].T)
        errors.append(np.linalg.norm(sol.y[:6, -1] - states[(j + 1) % N_ARCS]))
    return dict(
        u0=states[0].copy(),
        T=T,
        C=jacobi(states[0]),
        M=M,
        orbit=np.concatenate(arcs),
        closure=max(errors),
    )


def continue_multiple(u0, T, xL1):
    # Initialize the multiple-shooting nodes from equally spaced points on the corrected orbit.
    sol = integrate(u0, T, t_eval=np.arange(N_ARCS) * T / N_ARCS)
    U = np.r_[sol.y[:6].T.ravel(), T]
    records = [multiple_record(U)]
    previous = None
    ds, cap, floor = 0.04, 0.12, 1e-6
    print(
        "\nMultiple-shooting continuation\n  k      x0           ydot0          T          C         ds    it    closure"
    )
    report(0, records[0], 0, 0)
    full = orbit_record(u0, T)
    print(
        "Initial arc-product vs full STM relative error:",
        np.linalg.norm(records[0]["M"] - full["M"]) / np.linalg.norm(full["M"]),
    )
    for k in range(1, 151):
        # Use the null space of the continuity/phase Jacobian to predict the next family member.
        _, DF = arc_system(U)
        direction = tangent(DF, previous)
        while ds >= floor:
            try:
                trial, it = multiple_correct(U, direction, ds)
                r = multiple_record(trial)
                if it > 7 or not valid_family(r, records[-1], xL1):
                    raise RuntimeError("Retry smaller step")
            except (RuntimeError, ValueError, np.linalg.LinAlgError):
                # Reduce the step after a failed correction or a suspected jump to another family.
                ds *= 0.5
                continue
            break
        else:
            print("Step floor reached")
            break
        records.append(r)
        report(k, r, ds, it)
        U, previous = trial, direction
        if U[0] > 0.95 or moon_distance(r) < 0.0045:
            break
        # Increase the step when Newton correction converges quickly.
        if it <= 3:
            ds = min(1.5 * ds, cap)
    return records


def save_family(records, name):
    prepare_output()
    # Store the quantities needed for the subsequent stability and manifold analysis.
    keys = ("u0", "T", "C", "M", "closure")
    np.savez(
        DATA_DIR / name, **{key: np.array([r[key] for r in records]) for key in keys}
    )


def plot_hodograph(records, multiple=None):
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 6.6))
    fig.subplots_adjust(left=0.08, right=0.96, top=0.88, bottom=0.18, wspace=0.30)
    for ax, key, label in zip(
        axes, ("C", "T"), ("Jacobi constant", "Period (nondimensional)")
    ):
        ax.plot(
            [r[key] for r in records],
            [r["u0"][0] for r in records],
            color=BLUE,
            marker="o",
            ms=3.5,
            label="Half-period shooting",
        )
        if multiple is not None:
            ax.plot(
                [r[key] for r in multiple],
                [r["u0"][0] for r in multiple],
                color=GREEN,
                ls="--",
                marker="s",
                mfc="none",
                ms=4,
                label="Multiple shooting",
            )
        ax.scatter(
            records[0][key],
            records[0]["u0"][0],
            color=CORAL,
            s=65,
            zorder=8,
            label="Initial corrected orbit",
        )
        ax.set(xlabel=label, ylabel=r"$x_0$ (nondimensional)")
        ax.grid(True, alpha=0.3)
        ax.set_title(label)
    fig.suptitle(
        "Earth-Moon: Lyapunov family hodograph"
        if multiple is None
        else "Earth-Moon: Continuation method comparison"
    )
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=3,
        bbox_to_anchor=(0.5, 0.035),
        frameon=False,
    )
    save_figure(
        fig,
        (
            "orbit_continuation/Hodograph_comparison.png"
            if multiple is not None
            else "orbit_continuation/Lyapunov_hodograph.png"
        ),
    )


def plot_family(records, xL1):
    fig, ax = plt.subplots(figsize=(9.5, 8.5))
    fig.subplots_adjust(left=0.12, right=0.92, top=0.88, bottom=0.17)
    for r, color in zip(records, plt.cm.viridis(np.linspace(0.15, 0.85, len(records)))):
        ax.plot(r["orbit"][:, 0], r["orbit"][:, 1], color=color, lw=1.1)
    ax.plot(
        records[0]["orbit"][:, 0],
        records[0]["orbit"][:, 1],
        color=CORAL,
        lw=2,
        label="Initial corrected orbit",
    )
    ax.scatter(xL1, 0, marker="+", color=INK, s=70, label="L1")
    ax.scatter(1 - MU_EM, 0, color=MUTED, s=35, label="Moon")
    xy = np.concatenate([r["orbit"][:, :2] for r in records])
    lo, hi = xy.min(axis=0), xy.max(axis=0)
    hi[0] = max(hi[0], 1 - MU_EM)
    center = (lo + hi) / 2
    span = 0.58 * max(hi - lo)
    style_axis(
        ax,
        (center[0] - span, center[0] + span),
        (center[1] - span, center[1] + span),
        "x (nondimensional)",
        "y (nondimensional)",
    )
    ax.set_box_aspect(1)
    fig.suptitle("Earth-Moon: L1 Lyapunov family")
    fig.legend(
        *ax.get_legend_handles_labels(),
        loc="lower center",
        ncol=3,
        bbox_to_anchor=(0.5, 0.035),
        frameon=False,
    )
    save_figure(fig, "orbit_continuation/Lyapunov_family.png")


def main():
    prepare_output()
    u0, T = starting_orbit()
    _, _, equilibrium, *_ = initial_guess()
    xL1 = equilibrium[0]
    records = continue_half(u0, T, xL1)
    save_family(records, "lyapunov_family.npz")
    plot_hodograph(records)
    plot_family(records, xL1)
    multiple = continue_multiple(u0, T, xL1)
    save_family(multiple, "multiple_shooting_family.npz")
    plot_hodograph(records, multiple)
    print(f"\nFigures saved to: {FIG_DIR / 'orbit_continuation'}")


if __name__ == "__main__":
    main()
