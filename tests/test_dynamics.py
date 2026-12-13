import unittest

import numpy as np

import planar
import spatial
from equilibrium_analysis import initial_guess
from orbit_correction import half_period_corrector


class DynamicsTests(unittest.TestCase):
    def test_libration_points(self):
        # Equilibria should have zero acceleration and velocity in the rotating frame.
        for mu in (planar.MU_EM, planar.MU_SE):
            for x, y in planar.libration_points(mu):
                np.testing.assert_allclose(
                    planar.equations(0, [x, y, 0, 0], mu), 0, atol=1e-9
                )

    def test_jacobians(self):
        cases = [
            (planar, np.array([0.85, 0.05, 0.01, -0.08])),
            (spatial, np.array([0.85, 0.05, 0.02, 0.01, -0.08, 0.02])),
        ]
        for model, state in cases:
            n = len(state)
            h = 1e-6
            perturbations = h * np.eye(n)
            # Approximate each Jacobian column using centered finite differences.
            numerical = np.column_stack([
                (np.asarray(model.equations(0, state + du, planar.MU_EM))
                 - np.asarray(model.equations(0, state - du, planar.MU_EM))) / (2 * h)
                for du in perturbations
            ])
            analytic = model.jacobian(*state[:n // 2], planar.MU_EM)
            np.testing.assert_allclose(analytic, numerical, atol=1e-7, rtol=1e-7)

    def test_corrected_orbit(self):
        # Check that differential correction closes the orbit and conserves the Jacobi constant.
        guess, period, *_ = initial_guess()
        u0, T, _ = half_period_corrector(guess, period)
        sol = planar.integrate(u0, T)
        np.testing.assert_allclose(sol.y[:4, -1], u0, atol=1e-8, rtol=0)
        np.testing.assert_allclose(planar.jacobi(sol.y[:4]), planar.jacobi(u0), atol=1e-9, rtol=0)
        # The full-period STM should have unit determinant.
        M = sol.y[4:, -1].reshape(4, 4)
        self.assertAlmostEqual(np.linalg.det(M), 1, places=5)


if __name__ == '__main__':
    unittest.main()
