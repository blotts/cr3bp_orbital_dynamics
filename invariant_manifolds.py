"""Floquet stability, invariant manifold tubes, and a homoclinic excursion."""

import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

from planar import MU_EM, equations as planar_equations, two_omega
from spatial import PLANAR, VERTICAL, variational_equations
from equilibrium_analysis import initial_guess
from orbit_continuation import starting_orbit, continue_half, save_family
from plotting import INK, MUTED, BLUE, GREEN, CORAL, FIG_DIR, DATA_DIR
from plotting import prepare_output, save_figure, style_axis

MU = MU_EM
X_EARTH, X_MOON = -MU, 1 - MU
R_MOON = 0.0045
# Magnitude of the perturbation along the transported invariant direction.
EPS = 1e-4
# Number of equally spaced starting phases on the periodic orbit.
N_PHASES = 120
TOL = 1e-12


def load_family():
    # Use the saved continuation family or regenerate it when needed.
    path = DATA_DIR / "lyapunov_family.npz"
    if not path.exists():
        print("Lyapunov family not found; recomputing half-period continuation.")
        u0, T = starting_orbit()
        _, _, equilibrium, *_ = initial_guess()
        records = continue_half(u0, T, equilibrium[0])
        save_family(records, path.name)
    with np.load(path) as data:
        return {key: data[key] for key in ("u0", "T", "C", "M")}


def stability_indices(family):
    x = family["u0"][:, 0]
    C = family["C"]
    # Extract the planar and vertical blocks of the spatial monodromy matrices.
    Mp = family["M"][:, PLANAR][:, :, PLANAR]
    Mz = family["M"][:, VERTICAL][:, :, VERTICAL]
    # Subtract the two trivial unit eigenvalues from the planar trace only.
    nu_p = (np.trace(Mp, axis1=1, axis2=2) - 2) / 2
    nu_z = np.trace(Mz, axis1=1, axis2=2) / 2
    print("\nMonodromy verification")
    for i in sorted(set([0, len(x) // 2, len(x) - 1])):
        values = np.linalg.eigvals(Mp[i])
        lam = values[np.argmax(np.abs(values))]
        print(f'x0 = {x[i]:.9f}: det M = {np.linalg.det(family["M"][i]):.10f}')
        print(f"  Planar multipliers: {values}")
        print(f"  nu_p = {nu_p[i]:.9f}; (lambda + 1/lambda)/2 = {(lam + 1 / lam) / 2}")
    # Locate candidate bifurcations by interpolating crossings of nu = +/- 1.
    crossings = []
    print("\nInterpolated bifurcations")
    for block, values in [("Planar", nu_p), ("Vertical", nu_z)]:
        for level in (1, -1):
            for i in range(len(x) - 1):
                if (values[i] - level) * (values[i + 1] - level) < 0:
                    # Interpolate x0 and C between adjacent stored orbits; this is not a refined bifurcation solve.
                    f = (level - values[i]) / (values[i + 1] - values[i])
                    xc = x[i] + f * (x[i + 1] - x[i])
                    cc = C[i] + f * (C[i + 1] - C[i])
                    if block == "Vertical" and level == 1:
                        kind = "Halo" if values[i] < level else "Axial"
                    else:
                        kind = (
                            "Period doubling" if level == -1 else "Planar bifurcation"
                        )
                    crossings.append((block, level, xc, cc, kind))
                    print(
                        f"{block}, nu = {level:+d}: x0 = {xc:.9f}, C = {cc:.9f} | {kind}"
                    )
    print("Planar instability throughout:", np.all(np.abs(nu_p) > 1))
    np.savetxt(
        DATA_DIR / "family_stability.csv",
        np.column_stack((x, C, nu_p, nu_z)),
        delimiter=",",
        header="x0,C,nu_p,nu_z",
        comments="",
    )
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 6.6))
    fig.subplots_adjust(left=0.08, right=0.96, top=0.88, bottom=0.16, wspace=0.30)
    axes[0].semilogy(x, nu_p, color=BLUE, marker="o", ms=3.5)
    axes[0].set_title("Planar stability")
    axes[0].set(xlabel=r"$x_0$ (nondimensional)", ylabel=r"$\nu_p$")
    axes[1].plot(x, nu_z, color=GREEN, marker="o", ms=3.5)
    for level in (-1, 1):
        axes[1].axhline(level, color=MUTED, ls="--", lw=1)
    for block, level, xc, cc, kind in crossings:
        ax = axes[1] if block == "Vertical" else axes[0]
        ax.scatter(xc, level, color=CORAL, s=45, zorder=5)
        ax.annotate(
            f"{kind}\n$x_0$ = {xc:.5f}\n$C$ = {cc:.5f}",
            (xc, level),
            xytext=(5, -42 if kind == "Halo" else 12),
            textcoords="offset points",
            fontsize=8,
        )
    axes[1].set_title("Vertical stability")
    axes[1].set(xlabel=r"$x_0$ (nondimensional)", ylabel=r"$\nu_z$")
    for ax in axes:
        ax.grid(True, alpha=0.3)
    fig.suptitle("Earth-Moon: Lyapunov family stability")
    save_figure(fig, "invariant_manifolds/Lyapunov_stability_indices.png")


def orbit_directions(family):
    # Select the stored orbit nearest x0 = 0.853.
    i = np.argmin(np.abs(family["u0"][:, 0] - 0.853))
    u0, T, C, M = (family[key][i] for key in ("u0", "T", "C", "M"))
    Mp = M[np.ix_(PLANAR, PLANAR)]
    values, vectors = np.linalg.eig(Mp)
    # The largest and smallest magnitude planar eigenvalues identify unstable and stable directions.
    vu = vectors[:, np.argmax(np.abs(values))].real
    vs = vectors[:, np.argmin(np.abs(values))].real
    # Use dense STM output so that phases can also be refined by root finding.
    sol = solve_ivp(
        variational_equations,
        (0, T),
        np.r_[u0, np.eye(6).ravel()],
        args=(MU,),
        method="DOP853",
        rtol=TOL,
        atol=TOL,
        dense_output=True,
    )
    if not sol.success:
        raise RuntimeError(sol.message)
    print(f"\nSelected orbit: u0 = {u0}, T = {T:.9f}, C = {C:.9f}")
    print("Planar multipliers:", values)
    return sol, T, C, vu, vs


def seed(sol, theta, v, sign):
    """Transport a monodromy eigenvector to the selected orbital phase."""
    # Evaluate the state and STM at the requested phase using dense output.
    state = sol.sol(theta)
    phi = state[6:].reshape(6, 6)[np.ix_(PLANAR, PLANAR)]
    # Transport the eigenvector at phase zero with Phi(theta). Normalize before perturbing.
    direction = phi @ v
    return state[:6][PLANAR] + sign * EPS * direction / np.linalg.norm(direction)


def earth_plane(t, u, mu):
    return u[0] - X_EARTH


def moon_plane(t, u, mu):
    return u[0] - X_MOON


# Use the vertical planes through the primaries as terminal sections.
earth_plane.terminal = moon_plane.terminal = True


def tube_arc(u, sense):
    """Propagate to the Earth or Moon plane in the requested time direction."""
    sol = solve_ivp(
        planar_equations,
        (0, sense * 12),
        u,
        args=(MU,),
        method="DOP853",
        rtol=TOL,
        atol=TOL,
        events=(earth_plane, moon_plane),
        max_step=0.05,
    )
    if not sol.success or sol.status != 1:
        raise RuntimeError("Manifold did not reach either primary plane")
    return sol, "Moon" if len(sol.t_events[1]) else "Earth"


def tube_branches(sol, T, vu, vs):
    phases = np.arange(N_PHASES) * T / N_PHASES
    branches = {}
    signs = {}
    # Integrate unstable seeds forward and stable seeds backward in time.
    for name, v, sense in [("Unstable", vu, 1), ("Stable", vs, -1)]:
        # The two signs of an eigenvector give the two local manifold branches.
        for sign in (-1, 1):
            # Determine which primary plane the branch reaches before sampling all phases.
            _, side = tube_arc(seed(sol, 0, v, sign), sense)
            signs[name, side] = sign
            arcs = []
            for theta in phases:
                arc, actual = tube_arc(seed(sol, theta, v, sign), sense)
                if actual != side:
                    print(
                        f"Warning: {name} branch changed destination at phase {theta:.6f}"
                    )
                arcs.append(arc.y.T)
            branches[name, side] = arcs
            print(f"{name} / {side}: {len(arcs)} trajectories")
    return branches, signs


def forbidden(ax, C, xlim, ylim):
    x, y = np.meshgrid(np.linspace(*xlim, 1000), np.linspace(*ylim, 650))
    # Shade the forbidden region at the reference orbit's Jacobi constant.
    with np.errstate(divide="ignore"):
        Z = two_omega(x, y, MU)
    ax.contourf(x, y, Z, levels=[0, C], colors=["#E8EEF5"], zorder=0)
    ax.contour(x, y, Z, levels=[C], colors=["#B8C6D7"], linewidths=0.65, zorder=1)


def plot_tubes(sol, T, C, branches):
    orbit = sol.sol(np.linspace(0, T, 1200))[:6].T
    points = np.concatenate([a[:, :2] for arcs in branches.values() for a in arcs])
    xlim = (
        min(X_EARTH, points[:, 0].min()) - 0.04,
        max(X_MOON, points[:, 0].max()) + 0.04,
    )
    ymax = max(0.1, np.max(np.abs(points[:, 1])) + 0.03)
    ylim = (-ymax, ymax)
    fig, ax = plt.subplots(figsize=(12, 8))
    fig.subplots_adjust(left=0.08, right=0.95, top=0.88, bottom=0.16)
    forbidden(ax, C, xlim, ylim)
    for name, color in [("Unstable", CORAL), ("Stable", BLUE)]:
        first = True
        for side in ("Earth", "Moon"):
            for arc in branches[name, side]:
                ax.plot(
                    arc[:, 0],
                    arc[:, 1],
                    color=color,
                    lw=0.65,
                    alpha=0.48,
                    label=name if first else None,
                    zorder=3,
                )
                first = False
    ax.plot(orbit[:, 0], orbit[:, 1], color=INK, lw=2, label="Lyapunov orbit", zorder=5)
    ax.scatter([X_EARTH, X_MOON], [0, 0], color=[BLUE, MUTED], s=[65, 35], zorder=8)
    for x, label in [(X_EARTH, "Earth"), (X_MOON, "Moon")]:
        ax.annotate(
            label, (x, 0), xytext=(0, 9), textcoords="offset points", ha="center"
        )
    style_axis(ax, xlim, ylim, "x (nondimensional)", "y (nondimensional)")
    fig.suptitle("Earth-Moon: Stable and unstable manifold tubes")
    fig.legend(
        *ax.get_legend_handles_labels(),
        loc="lower center",
        ncol=3,
        bbox_to_anchor=(0.5, 0.035),
    )
    save_figure(fig, "invariant_manifolds/Lyapunov_manifold_tubes.png")


def y_crossing(t, u, mu):
    return u[1]


def far_side_cut(u, sense):
    # Integrate in short intervals; ignore crossings on the Earth side.
    t = 0.0
    state = u.copy()
    for i in range(24):
        arc = solve_ivp(
            planar_equations,
            (t, t + sense * 0.5),
            state,
            args=(MU,),
            method="DOP853",
            rtol=TOL,
            atol=TOL,
            events=y_crossing,
            max_step=0.04,
        )
        if not arc.success:
            raise RuntimeError(arc.message)
        for time, crossing in zip(arc.t_events[0], arc.y_events[0]):
            # Keep the first noninitial x-axis crossing beyond the Moon.
            if crossing[0] > X_MOON and abs(time) > 1e-9:
                return crossing, abs(time)
        t, state = arc.t[-1], arc.y[:, -1]
    raise RuntimeError("No far-side crossing within 12 time units")


def homoclinic_connection(sol, T, C, vu, vs, signs):
    phases = np.arange(N_PHASES) * T / N_PHASES
    # Collect the Moon-side stable and unstable manifold cuts on the far-side section.
    cuts = {}
    # Integrate unstable seeds forward and stable seeds backward in time.
    for name, v, sense in [("Unstable", vu, 1), ("Stable", vs, -1)]:
        sign = signs[name, "Moon"]
        cuts[name] = np.array(
            [far_side_cut(seed(sol, theta, v, sign), sense)[0] for theta in phases]
        )
    print(
        "\nA common section point represents a trajectory on both W^u and W^s: a homoclinic connection."
    )

    # Symmetry maps (x,0,vx,vy) to (x,0,-vx,vy).
    # Refine a zero of vx on the unstable cut, rejecting section discontinuities.
    def cut(theta):
        return far_side_cut(seed(sol, theta % T, vu, signs["Unstable", "Moon"]), 1)

    # Find sign changes of vx across adjacent samples of orbital phase.
    candidates = []
    vx = cuts["Unstable"][:, 2]
    # Include the last-to-first interval because the orbital phase is periodic.
    for i in range(N_PHASES):
        j = (i + 1) % N_PHASES
        if vx[i] * vx[j] <= 0:
            theta = brentq(
                lambda q: cut(q)[0][2], phases[i], (i + 1) * T / N_PHASES, xtol=1e-12
            )
            u, time = cut(theta)
            # Reject discontinuities in the section map and intersections inside the Moon.
            if abs(u[2]) < 1e-7 and u[0] > X_MOON + R_MOON:
                candidates.append((u, time))
    if not candidates:
        raise RuntimeError("No resolved exterior symmetric intersection")
    # Prefer the farthest exterior intersection, i.e. the single lunar loop.
    u, time = max(candidates, key=lambda item: item[0][0])
    # Project the numerical intersection onto the exact symmetry section and C.
    u[1:3] = 0.0
    u[3] = np.copysign(np.sqrt(two_omega(u[0], 0, MU) - C), u[3])
    print(f"Homoclinic section: {u}, one-way time = {time:.9f}, C = {C:.9f}")
    print(f"Distance beyond Moon = {(u[0] - X_MOON) * 384400:.1f} km")
    np.savez(
        DATA_DIR / "manifold_cuts.npz",
        phase=phases,
        unstable=cuts["Unstable"],
        stable=cuts["Stable"],
        intersection=u,
        excursion_time=time,
        C=C,
    )
    fig, ax = plt.subplots(figsize=(9.5, 7))
    fig.subplots_adjust(left=0.12, right=0.95, top=0.88, bottom=0.22)
    ax.axvspan(X_MOON, X_MOON + R_MOON, color="#E8EEF5", label="Inside lunar radius")
    ax.axvline(X_MOON + R_MOON, color=MUTED, ls="--", lw=1)
    for name, color in [("Unstable", CORAL), ("Stable", BLUE)]:
        data = np.vstack((cuts[name], cuts[name][0]))
        ax.plot(
            data[:, 0], data[:, 2], color=color, lw=1.3, marker=".", ms=3, label=name
        )
    ax.scatter(u[0], 0, color=INK, s=45, zorder=8, label="Homoclinic intersection")
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.set(xlabel="x (nondimensional)", ylabel=r"$\dot{x}$ (nondimensional)")
    ax.set_xlim(X_MOON - 0.001, max(np.max(c[:, 0]) for c in cuts.values()) + 0.003)
    fig.suptitle("Far-side section: Manifold cuts")
    fig.legend(
        *ax.get_legend_handles_labels(),
        loc="lower center",
        ncol=2,
        bbox_to_anchor=(0.5, 0.025),
    )
    save_figure(fig, "invariant_manifolds/Homoclinic_section.png")
    # Propagate both time directions from the projected section state.
    # This reconstructs a finite approximation to the homoclinic trajectory.
    trajectories = []
    for sense in (-1, 1):
        arc = solve_ivp(
            planar_equations,
            (0, sense * time),
            u,
            args=(MU,),
            method="DOP853",
            rtol=TOL,
            atol=TOL,
            t_eval=np.linspace(0, sense * time, 1200),
        )
        if not arc.success:
            raise RuntimeError(arc.message)
        trajectories.append(arc.y.T)
    orbit = sol.sol(np.linspace(0, T, 1000))[:6].T
    xy = np.concatenate([orbit[:, :2], *[a[:, :2] for a in trajectories]])
    lo, hi = xy.min(axis=0), xy.max(axis=0)
    center = (lo + hi) / 2
    span = 0.60 * max(hi - lo)
    xlim, ylim = (center[0] - span, center[0] + span), (
        center[1] - span,
        center[1] + span,
    )
    fig, ax = plt.subplots(figsize=(9, 8.5))
    fig.subplots_adjust(left=0.12, right=0.95, top=0.88, bottom=0.17)
    forbidden(ax, C, xlim, ylim)
    ax.plot(orbit[:, 0], orbit[:, 1], color=INK, lw=2, label="Lyapunov orbit")
    labels = (
        "Backward from section (unstable leg)",
        "Forward from section (stable leg)",
    )
    for a, color, label in zip(trajectories, (CORAL, BLUE), labels):
        ax.plot(a[:, 0], a[:, 1], color=color, lw=1.8, label=label)
    ax.add_patch(plt.Circle((X_MOON, 0), R_MOON, color=MUTED, label="Moon", zorder=6))
    ax.scatter(u[0], 0, color=GREEN, s=40, zorder=8, label="Section intersection")
    style_axis(ax, xlim, ylim, "x (nondimensional)", "y (nondimensional)")
    ax.set_box_aspect(1)
    fig.suptitle("Earth-Moon: Homoclinic excursion")
    fig.legend(
        *ax.get_legend_handles_labels(),
        loc="lower center",
        ncol=2,
        bbox_to_anchor=(0.5, 0.025),
        fontsize=8,
    )
    save_figure(fig, "invariant_manifolds/Homoclinic_trajectory.png")


def main():
    prepare_output()
    family = load_family()
    stability_indices(family)
    sol, T, C, vu, vs = orbit_directions(family)
    branches, signs = tube_branches(sol, T, vu, vs)
    plot_tubes(sol, T, C, branches)
    homoclinic_connection(sol, T, C, vu, vs, signs)
    print(f"\nFigures saved to: {FIG_DIR / 'invariant_manifolds'}")


if __name__ == "__main__":
    main()
