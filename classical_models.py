"""Models that only use data (no physics): polynomial and smoothing spline."""
import numpy as np
from scipy.interpolate import make_smoothing_spline


class PolynomialModel:
    """Polynomial in t for x and y. The degree is chosen by leave-one-out validation."""

    def __init__(self, degrees=range(1, 7)):
        self.degrees = degrees

    @staticmethod
    def _loo_error(t, p, d):
        A = np.polynomial.chebyshev.chebvander(2 * t / t.max() - 1, d)
        H = A @ np.linalg.pinv(A)
        return np.mean(((p - H @ p) / (1 - np.diag(H))[:, None]) ** 2)

    def fit(self, t, p):
        ok = [d for d in self.degrees if d < len(t) - 1]
        self.degree = min(ok, key=lambda d: self._loo_error(t, p, d))
        self.polys = [np.polynomial.Polynomial.fit(t, p[:, j], self.degree) for j in (0, 1)]
        return self

    def predict(self, t):
        """Position, velocity and acceleration, each (len(t), 2)."""
        return tuple(np.stack([q.deriv(k)(t) if k else q(t) for q in self.polys], -1)
                     for k in (0, 1, 2))


class SplineModel:
    """Cubic smoothing spline; the smoothing is chosen by generalized cross-validation."""

    def fit(self, t, p):
        self.splines = [make_smoothing_spline(t, p[:, j]) for j in (0, 1)]
        return self

    def predict(self, t):
        return tuple(np.stack([s(t, nu=k) for s in self.splines], -1) for k in (0, 1, 2))


CLASSICAL = {"Polynomial": PolynomialModel, "Spline": SplineModel}
