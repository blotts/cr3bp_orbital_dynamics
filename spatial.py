"""Spatial CR3BP dynamics and state transition matrix propagation."""

import numpy as np
from scipy.integrate import solve_ivp

from planar import MU_EM

TOL = 1e-12
# Indices of the planar and vertical components in the six-dimensional state.
PLANAR = [0, 1, 3, 4]
VERTICAL = [2, 5]


def equations(t, u, mu=MU_EM):
    x, y, z, vx, vy, vz = u
    # Position vectors relative to the two primaries.
    r1 = np.array([x + mu, y, z])
    r2 = np.array([x - 1 + mu, y, z])
    # Effective potential gradient: centrifugal acceleration plus both gravitational terms.
    grad = (
        np.array([x, y, 0.0])
        - (1 - mu) * r1 / np.linalg.norm(r1) ** 3
        - mu * r2 / np.linalg.norm(r2) ** 3
    )
    return np.r_[u[3:], grad + [2 * vy, -2 * vx, 0]]


def jacobian(x, y, z, mu=MU_EM):
    """Jacobian in state order (x, y, z, vx, vy, vz)."""
    # Start the Hessian with the centrifugal contribution; add the gravity Hessian of each primary.
    H = np.diag([1.0, 1.0, 0.0])
    for r, mass in (
        (np.array([x + mu, y, z]), 1 - mu),
        (np.array([x - 1 + mu, y, z]), mu),
    ):
        d = np.linalg.norm(r)
        H += mass * (3 * np.outer(r, r) / d**5 - np.eye(3) / d**3)
    # Velocity derivatives arise from Coriolis acceleration; there is no z Coriolis term.
    B = np.array([[0, 2, 0], [-2, 0, 0], [0, 0, 0]])
    return np.block([[np.zeros((3, 3)), np.eye(3)], [H, B]])


def variational_equations(t, state, mu):
    # Propagate the 6-state trajectory and 36 entries of the STM together.
    u = state[:6]
    phi = state[6:].reshape(6, 6)
    return np.r_[equations(t, u, mu), (jacobian(*u[:3], mu) @ phi).ravel()]


def upward_crossing(t, state, mu):
    return state[1]


# Use the same upward y = 0 section as in the planar model.
upward_crossing.direction = 1
upward_crossing.terminal = True


def integrate(u0, T, mu=MU_EM, section=False, t_eval=None):
    # Initialize the spatial STM as the identity and propagate it with the state.
    sol = solve_ivp(
        variational_equations,
        (0, T),
        np.r_[u0, np.eye(6).ravel()],
        args=(mu,),
        method="DOP853",
        rtol=TOL,
        atol=TOL,
        events=upward_crossing if section else None,
        t_eval=t_eval,
    )
    if not sol.success or (section and (sol.status != 1 or sol.t[-1] <= 0)):
        raise RuntimeError("Integration or section crossing failed")
    return sol


def jacobi(u, mu=MU_EM):
    # C = 2*Omega - |v|^2; supports both a single state and a history of states.
    x, y, z = u[:3]
    return (
        x * x
        + y * y
        + 2 * (1 - mu) / np.sqrt((x + mu) ** 2 + y * y + z * z)
        + 2 * mu / np.sqrt((x - 1 + mu) ** 2 + y * y + z * z)
        - np.sum(u[3:] ** 2, axis=0)
    )
