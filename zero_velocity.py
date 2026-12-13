"""Zero-velocity curves, Hill-scale geometry, and lunar Poincaré section."""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

from planar import MU_EM, MU_SE, equations, libration_points, two_omega
from plotting import (
    COLORS,
    INK,
    BLUE,
    CORAL,
    FIG_DIR,
    prepare_output,
    save_figure,
    style_axis,
)

# Choose C above C1 so the allowed region surrounding the Moon is closed.
C_SECTION = 3.19
# Lunar radius in units of the Earth-Moon separation.
R_MOON = 0.004520
ENERGY_COLORS = [COLORS[k] for k in ("purple", "blue", "green", "amber")]
REGIME_COLORS = ENERGY_COLORS + [COLORS["orange"]]
FORBIDDEN = "#E8EEF5"
BOUNDARY = "#263C57"


def mark_points(ax, mu, points, labels=True, compact=False):
    primary_colors = ("#E7A23B", BLUE) if mu < 1e-4 else (BLUE, "#64748B")
    ax.scatter(
        [-mu, 1 - mu],
        [0, 0],
        s=[56, 34] if not compact else [35, 24],
        c=primary_colors,
        edgecolors="white",
        linewidths=1.1,
        zorder=10,
    )
    ax.scatter(
        points[:, 0],
        points[:, 1],
        s=42 if not compact else 27,
        marker="+",
        c=CORAL,
        linewidths=1.6,
        zorder=11,
    )
    if not labels:
        return
    # At the Sun-Earth scale, L1 and L2 overlap visually in the global plot.
    if mu < 1e-4:
        selected = [
            (2, "L3", (6, 5)),
            (3, "L4", (5, 5)),
            (4, "L5", (5, -12)),
            (0, "L1/L2", (5, 6)),
        ]
    else:
        selected = [
            (0, "L1", (5, 7)),
            (1, "L2", (5, -12)),
            (2, "L3", (5, 6)),
            (3, "L4", (6, 5)),
            (4, "L5", (6, -12)),
        ]
    for index, label, offset in selected:
        ax.annotate(
            label,
            points[index],
            xytext=offset,
            textcoords="offset points",
            fontsize=7.5 if compact else 8.5,
            weight="medium",
            color=INK,
            zorder=12,
        )


def plot_regimes(name, mu, values, points):
    grid = np.linspace(-2, 2, 1000)
    X, Y = np.meshgrid(grid, grid)
    # Cap the potential near its singularities before contouring.
    Z = np.minimum(two_omega(X, Y, mu), 20)

    fig = plt.figure(figsize=(15.5, 10))
    gs = fig.add_gridspec(
        2, 6, left=0.06, right=0.96, top=0.88, bottom=0.11, wspace=0.65, hspace=0.47
    )
    cells = [
        (0, slice(0, 2)),
        (0, slice(2, 4)),
        (0, slice(4, 6)),
        (1, slice(1, 3)),
        (1, slice(3, 5)),
    ]
    descriptors = [
        "Closed necks",
        "L1 neck open",
        "L1 / L2 open",
        "Exterior accessible",
        "All regions connected",
    ]

    # The region 2*Omega < C is forbidden because the squared speed would be negative.
    for i, (C, (row, cols)) in enumerate(zip(values, cells)):
        ax = fig.add_subplot(gs[row, cols])
        ax.contourf(X, Y, Z, levels=[0, C], colors=[FORBIDDEN], zorder=1)
        if Z.min() < C:
            ax.contour(
                X,
                Y,
                Z,
                levels=[C],
                colors=[REGIME_COLORS[i]],
                linewidths=1.75,
                zorder=4,
            )
        mark_points(ax, mu, points, compact=True)
        style_axis(ax, (-2, 2), (-2, 2))
        ax.set_title(
            f"{descriptors[i]}\n$C = {C:.9f}$", fontsize=11.5, color=INK, pad=12
        )

    fig.suptitle(f"{name}: Zero-velocity regimes")
    fig.legend(
        handles=[
            Patch(facecolor=FORBIDDEN, label="Forbidden region"),
            Line2D([], [], color=BOUNDARY, lw=1.7, label="Zero-velocity boundary"),
            Line2D(
                [],
                [],
                marker="+",
                color=CORAL,
                ls="None",
                ms=9,
                label="Libration points",
            ),
        ],
        loc="lower center",
        ncol=3,
        bbox_to_anchor=(0.5, 0.027),
        frameon=False,
        fontsize=10,
    )
    save_figure(fig, f"zero_velocity/{name}_regimes.png")


def plot_critical(name, mu, points, critical):
    grid = np.linspace(-2, 2, 1200)
    X, Y = np.meshgrid(grid, grid)
    # Cap the potential near its singularities before contouring.
    Z = np.minimum(two_omega(X, Y, mu), 20)

    # Resolve the narrow necks by sampling a separate grid near the smaller primary.
    x_secondary = 1 - mu
    radius = 0.21 if mu > 1e-4 else 0.022
    zoom_x = np.linspace(x_secondary - radius, x_secondary + radius, 1000)
    zoom_y = np.linspace(-radius, radius, 1000)
    Xz, Yz = np.meshgrid(zoom_x, zoom_y)
    Zz = np.minimum(two_omega(Xz, Yz, mu), 20)

    fig, axes = plt.subplots(1, 2, figsize=(13.8, 7))
    fig.subplots_adjust(left=0.05, right=0.96, top=0.88, bottom=0.17, wspace=0.18)
    # Overlay the contours at the critical Jacobi constants in both windows.
    for ax, xx, yy, zz, limits in (
        (axes[0], X, Y, Z, (-2, 2, -2, 2)),
        (
            axes[1],
            Xz,
            Yz,
            Zz,
            (x_secondary - radius, x_secondary + radius, -radius, radius),
        ),
    ):
        for C, color in zip(critical[:4], ENERGY_COLORS):
            if zz.min() <= C:
                ax.contour(
                    xx, yy, zz, levels=[C], colors=[color], linewidths=2.0, zorder=5
                )
        # The C4 contour reduces to the isolated L4/L5 points.
        ax.scatter(
            points[3:5, 0],
            points[3:5, 1],
            s=115,
            marker="o",
            facecolors="none",
            edgecolors=ENERGY_COLORS[3],
            linewidths=1.8,
            zorder=8,
        )
        mark_points(ax, mu, points, compact=False)
        style_axis(ax, limits[:2], limits[2:])

    axes[0].set_title("Global structure", fontsize=12.5)
    axes[1].set_title("Near the smaller primary", fontsize=12.5)
    fig.suptitle(f"{name}: Critical zero-velocity curves")
    fig.legend(
        handles=[
            Line2D([], [], color=color, lw=2.5, label=rf"$C_{i}$ = {C:.9f}")
            for i, (C, color) in enumerate(zip(critical[:4], ENERGY_COLORS), start=1)
        ],
        loc="lower center",
        ncol=4,
        bbox_to_anchor=(0.5, 0.035),
        frameon=False,
        fontsize=10.5,
    )
    save_figure(fig, f"zero_velocity/{name}_critical.png")


def plot_sun_earth_zoom(mu, values, points):
    x_earth = 1 - mu
    # Hill radius gives the leading-order distance from the secondary to L1 and L2.
    hill_radius = (mu / 3) ** (1 / 3)
    x = np.linspace(x_earth - 0.02, x_earth + 0.02, 1000)
    y = np.linspace(-0.02, 0.02, 1000)
    X, Y = np.meshgrid(x, y)
    # Cap the potential near its singularities before contouring.
    Z = np.minimum(two_omega(X, Y, mu), 20)

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 6.6))
    fig.subplots_adjust(left=0.06, right=0.97, top=0.88, bottom=0.20, wspace=0.28)
    descriptions = ["Closed around Earth", "L1 gateway opens", "L1 and L2 open"]
    for i, (ax, C) in enumerate(zip(axes, values[:3])):
        ax.contourf(X, Y, Z, levels=[0, C], colors=[FORBIDDEN], zorder=1)
        ax.contour(
            X, Y, Z, levels=[C], colors=[REGIME_COLORS[i]], linewidths=1.9, zorder=4
        )
        ax.scatter(
            [x_earth], [0], s=52, c=BLUE, edgecolors="white", linewidths=1.2, zorder=8
        )
        ax.scatter(
            points[:2, 0],
            points[:2, 1],
            s=63,
            marker="+",
            c=CORAL,
            linewidths=1.7,
            zorder=9,
        )
        ax.add_patch(
            plt.Circle(
                (x_earth, 0),
                hill_radius,
                fill=False,
                color=BLUE,
                ls=(0, (4, 3)),
                lw=1.55,
                zorder=6,
            )
        )
        style_axis(ax, (x[0], x[-1]), (y[0], y[-1]))
        ax.ticklabel_format(axis="x", style="plain", useOffset=False)
        ax.set_title(f"{descriptions[i]}\n$C = {C:.9f}$", fontsize=11.8, pad=13)

    fig.suptitle("Sun-Earth: Hill-scale detail")
    fig.legend(
        handles=[
            Line2D([], [], color=BLUE, ls="--", lw=1.8, label="Hill-radius reference"),
            Patch(facecolor=FORBIDDEN, label="Forbidden region"),
            Line2D([], [], marker="+", color=CORAL, ls="None", ms=9, label="L1 / L2"),
        ],
        loc="lower center",
        ncol=3,
        bbox_to_anchor=(0.5, 0.045),
        frameon=False,
        fontsize=10,
    )
    save_figure(fig, "zero_velocity/Sun-Earth_zoom.png")


def poincare_section(points):
    mu = MU_EM
    x_moon = 1 - mu
    # At y = 0 the lunar region is bounded by roots of 2*Omega(x, 0) - C = 0.
    f = lambda x: two_omega(x, 0, mu) - C_SECTION
    xa = brentq(f, points[0, 0], x_moon - R_MOON)
    xb = brentq(f, x_moon + R_MOON, points[1, 0])
    print(f"\nMoon region at C = {C_SECTION}: xa = {xa:.9f}, xb = {xb:.9f}")

    # Sample 12 initial positions on each side of the Moon, avoiding its surface and the boundary.
    left = np.linspace(xa + 0.004, x_moon - 0.012, 12)
    right = np.linspace(x_moon + 0.012, xb - 0.004, 12)
    fig, ax = plt.subplots(figsize=(13.5, 7.1))
    fig.subplots_adjust(left=0.10, right=0.87, top=0.88, bottom=0.14)

    # On the section, the limiting velocity is vx = +/- sqrt(2*Omega - C).
    for x in (
        np.linspace(xa, x_moon - R_MOON, 1200),
        np.linspace(x_moon + R_MOON, xb, 1200),
    ):
        limit = np.sqrt(np.maximum(f(x), 0))
        ax.plot(x, limit, color=BOUNDARY, lw=1.5, zorder=5)
        ax.plot(x, -limit, color=BOUNDARY, lw=1.5, zorder=5)

    ax.axvspan(x_moon - R_MOON, x_moon + R_MOON, color="0.9", zorder=0)

    # Record every upward crossing of y = 0, without terminating the integration.
    def upward_crossing(t, state, mu):
        return state[1]

    upward_crossing.direction = 1

    # Terminate a trajectory when it reaches the lunar surface.
    def moon_impact(t, state, mu):
        return np.hypot(state[0] - x_moon, state[1]) - R_MOON

    moon_impact.direction = -1
    moon_impact.terminal = True

    max_drift = 0
    max_violation = 0
    total_crossings = 0
    cool = mcolors.LinearSegmentedColormap.from_list(
        "retrograde", ["#4F46E5", "#2563EB", "#06B6D4", "#10B981"]
    )
    warm = mcolors.LinearSegmentedColormap.from_list(
        "prograde", ["#9D174D", "#EF4444", "#F97316", "#F59E0B"]
    )
    colors = [*cool(np.linspace(0.08, 0.95, 12)), *warm(np.linspace(0.08, 0.95, 12))]

    for i, x0 in enumerate(np.r_[left, right], start=1):
        # Set y0 = vx0 = 0 and use the positive vy root of the Jacobi integral.
        state0 = [x0, 0, 0, np.sqrt(f(x0))]
        sol = solve_ivp(
            equations,
            (0, 300),
            state0,
            args=(mu,),
            method="DOP853",
            rtol=1e-12,
            atol=1e-12,
            events=(upward_crossing, moon_impact),
        )
        if not sol.success:
            raise RuntimeError(
                f"Integration failed for initial condition {i}: {sol.message}"
            )
        # Each event contributes a point (x, vx) to the Poincare map.
        crossings = sol.y_events[0]
        total_crossings += len(crossings)
        # Monitor energy conservation over the entire propagated trajectory.
        jacobi = two_omega(sol.y[0], sol.y[1], mu) - sol.y[2] ** 2 - sol.y[3] ** 2
        max_drift = max(max_drift, np.max(np.abs(jacobi - C_SECTION)))

        if len(crossings):
            # Check that every section point satisfies vx^2 <= 2*Omega(x, 0) - C.
            max_violation = max(
                max_violation, np.max(crossings[:, 2] ** 2 - f(crossings[:, 0]))
            )
            ax.scatter(
                crossings[:, 0],
                crossings[:, 2],
                color=colors[i - 1],
                s=11 if i <= 12 else 12,
                alpha=0.83 if i <= 12 else 0.55,
                marker="o" if i <= 12 else "^",
                edgecolors="none",
                rasterized=True,
                zorder=7,
            )
        if sol.status == 1:
            print(f"Initial condition {i:02d} (x0 = {x0:.6f}): Moon impact")

    cmap = mcolors.ListedColormap(colors)
    norm = mcolors.BoundaryNorm(np.arange(0.5, 25.5, 1), cmap.N)
    cax = fig.add_axes((0.9, 0.18, 0.018, 0.52))
    cb = fig.colorbar(
        plt.cm.ScalarMappable(norm=norm, cmap=cmap),
        cax=cax,
        ticks=[1, 4, 8, 12, 13, 16, 20, 24],
    )
    cb.ax.tick_params(labelsize=9, length=0, pad=5)
    cb.outline.set_visible(False)
    cb.set_label("Initial condition", fontsize=10, labelpad=8)

    ax.axvline(x_moon, color="0.4", lw=1.1, ls=(0, (2, 4)), zorder=2)
    ax.axhline(0, color=COLORS["axis"], lw=0.8, zorder=2)
    ax.set(
        xlim=(xa - 0.01, xb + 0.01),
        ylim=(-1.35, 1.35),
        xlabel="x (nondimensional)",
        ylabel=r"$\dot{x}$ (nondimensional)",
    )
    ax.grid(True, color=COLORS["grid"], alpha=0.30, linewidth=0.65)
    ax.text(
        0.24,
        0.96,
        "Retrograde",
        transform=ax.transAxes,
        ha="center",
        va="top",
        color="#1D4ED8",
        fontsize=9.5,
        weight="normal",
    )
    ax.text(
        0.79,
        0.96,
        "Prograde",
        transform=ax.transAxes,
        ha="center",
        va="top",
        color="#C2410C",
        fontsize=9.5,
        weight="normal",
    )
    ax.annotate(
        "Moon",
        xy=(x_moon, 0.02),
        xytext=(0, 11),
        textcoords="offset points",
        ha="center",
        color="k",
        fontsize=9,
        weight="bold",
        zorder=12,
    )
    fig.suptitle("Earth-Moon: Poincaré section")
    save_figure(fig, "zero_velocity/Earth-Moon_Poincare.png")
    print(
        f"Crossings: {total_crossings} | Max Jacobi drift: {max_drift:.3e}"
        f" | Max boundary violation: {max_violation:.3e}"
    )


def main():
    prepare_output()
    systems = {
        "Earth-Moon": (MU_EM, [3.20, 3.18, 3.10, 3.00, 2.98]),
        "Sun-Earth": (MU_SE, [3 + d for d in (9.5e-4, 8.88e-4, 4e-4, 0, -1e-5)]),
    }

    for name, (mu, C_values) in systems.items():
        points = libration_points(mu)
        # At a libration point the velocity is zero, so Ci = 2*Omega(Li).
        critical = two_omega(points[:, 0], points[:, 1], mu)
        print(f"\n{name}: libration points and critical Jacobi constants")
        for i, ((x, y), C) in enumerate(zip(points, critical), start=1):
            print(f"L{i}: x = {x: .9f}, y = {y: .9f}, C{i} = {C:.9f}")
        plot_regimes(name, mu, C_values, points)
        plot_critical(name, mu, points, critical)
        if name == "Sun-Earth":
            hill = (mu / 3) ** (1 / 3)
            print(
                f"Hill radius = {hill:.9f}; L1 distance = {1 - mu - points[0, 0]:.9f}; "
                f"L2 distance = {points[1, 0] - (1 - mu):.9f}"
            )
            plot_sun_earth_zoom(mu, C_values, points)
        else:
            earth_moon_points = points

    poincare_section(earth_moon_points)
    print(f"\nFigures saved to: {FIG_DIR / 'zero_velocity'}")


if __name__ == "__main__":
    main()
