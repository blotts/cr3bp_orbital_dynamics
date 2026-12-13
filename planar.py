"""Planar CR3BP dynamics in the rotating frame."""

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

# Mass parameter mu = m2 / (m1 + m2). Primary separation and angular rate are unity.
MU_EM = 0.012150585
MU_SE = 3.003e-6
TOL = 1e-12


def two_omega(x, y, mu):
    """Twice the effective potential; C = 2 Omega - v^2."""
    # Distances to the primaries at x = -mu and x = 1 - mu.
    r1 = np.hypot(x + mu, y)
    r2 = np.hypot(x - 1 + mu, y)
    return x**2 + y**2 + 2 * (1 - mu) / r1 + 2 * mu / r2


def omega_gradient(x, y, mu):
    # Differentiate the effective potential with respect to x and y.
    r1_cubed = ((x + mu) ** 2 + y**2) ** 1.5
    r2_cubed = ((x - 1 + mu) ** 2 + y**2) ** 1.5
    omega_x = x - (1 - mu) * (x + mu) / r1_cubed - mu * (x - 1 + mu) / r2_cubed
    omega_y = y - (1 - mu) * y / r1_cubed - mu * y / r2_cubed
    return omega_x, omega_y


def equations(t, state, mu):
    x, y, vx, vy = state
    omega_x, omega_y = omega_gradient(x, y, mu)
    # The rotating-frame acceleration includes the Coriolis terms 2*vy and -2*vx.
    return [vx, vy, 2 * vy + omega_x, -2 * vx + omega_y]


def libration_points(mu):
    x1, x2 = -mu, 1 - mu
    # On y = 0, solve Omega_x = 0 separately in the three intervals separated by the primaries.
    f = lambda x: omega_gradient(x, 0, mu)[0]
    l1 = brentq(f, x1 + 1e-9, x2 - 1e-9)
    l2 = brentq(f, x2 + 1e-9, 2)
    l3 = brentq(f, -2, x1 - 1e-9)
    # The triangular equilibria L4 and L5 have closed-form coordinates.
    return np.array(
        [
            [l1, 0],
            [l2, 0],
            [l3, 0],
            [0.5 - mu, np.sqrt(3) / 2],
            [0.5 - mu, -np.sqrt(3) / 2],
        ]
    )


def jacobian(x, y, mu):
    """Jacobian in state order (x, y, vx, vy)."""
    dx1, dx2 = x + mu, x - 1 + mu
    r1, r2 = np.hypot(dx1, y), np.hypot(dx2, y)
    # Second derivatives of Omega form the position-dependent part of the Jacobian.
    common = 1 - (1 - mu) / r1**3 - mu / r2**3
    omega_xx = common + 3 * (1 - mu) * dx1**2 / r1**5 + 3 * mu * dx2**2 / r2**5
    omega_yy = common + 3 * (1 - mu) * y**2 / r1**5 + 3 * mu * y**2 / r2**5
    omega_xy = 3 * (1 - mu) * dx1 * y / r1**5 + 3 * mu * dx2 * y / r2**5
    # The upper rows give position derivatives; the lower rows give acceleration derivatives.
    return np.array(
        [
            [0, 0, 1, 0],
            [0, 0, 0, 1],
            [omega_xx, omega_xy, 0, 2],
            [omega_xy, omega_yy, -2, 0],
        ]
    )


def variational_equations(t, state, mu):
    """Propagate the state and flattened STM using Phi_dot = A Phi."""
    # The integrator carries 4 state variables followed by the 16 STM entries.
    u = state[:4]
    phi = state[4:].reshape(4, 4)
    return np.r_[equations(t, u, mu), (jacobian(u[0], u[1], mu) @ phi).ravel()]


def upward_crossing(t, state, mu):
    return state[1]


# Stop at an upward crossing of y = 0 (vy > 0), rather than the initial downward crossing.
upward_crossing.direction = 1
upward_crossing.terminal = True


def integrate(u0, T, mu=MU_EM, section=False, t_eval=None):
    # Start with Phi(0) = I so the STM maps initial perturbations to time t.
    state0 = np.r_[u0, np.eye(4).ravel()]
    sol = solve_ivp(
        variational_equations,
        (0, T),
        state0,
        args=(mu,),
        method="DOP853",
        rtol=TOL,
        atol=TOL,
        t_eval=t_eval,
        events=upward_crossing if section else None,
    )
    if not sol.success:
        raise RuntimeError(sol.message)
    # A section shot must terminate at a nonzero crossing time.
    if section and (sol.status != 1 or sol.t[-1] <= 0):
        raise RuntimeError("No nontrivial upward crossing found")
    return sol


def jacobi(u, mu=MU_EM):
    # The Jacobi constant should remain fixed along an unforced trajectory.
    return two_omega(u[0], u[1], mu) - u[2] ** 2 - u[3] ** 2
