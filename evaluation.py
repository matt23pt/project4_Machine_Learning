"""Metrics shared by all models and classical simulator fit."""
import numpy as np
from scipy.optimize import least_squares

from simulate_projectile import C, G, M, T_MAX, flight_time, simulate

T_FLIGHT = flight_time()
T_EVAL = np.linspace(0, T_FLIGHT, 400)
T_LONG = np.linspace(0, T_MAX, 1001)
TRUE = simulate(T_EVAL)


def residual_norm(vel, acc, c=C):
    """Norm of the residual of the equations of motion with the true drag (m/s^2)."""
    r = acc + c / M * np.linalg.norm(vel, axis=-1, keepdims=True) * vel + np.array([0, G])
    return np.linalg.norm(r, axis=-1)


def impact(pos):
    """(time of flight, range, maximum height). NaN if it does not land before T_MAX."""
    y = pos[:, 1]
    h = y.max()
    i = np.where((T_LONG[:-1] > 0.5) & (y[:-1] > 0) & (y[1:] <= 0))[0]
    if len(i) == 0:
        return np.nan, np.nan, h
    i = i[0]
    w = y[i] / (y[i] - y[i + 1])
    return (T_LONG[i] + w * (T_LONG[i + 1] - T_LONG[i]),
            pos[i, 0] + w * (pos[i + 1, 0] - pos[i, 0]), h)


def observed_mask(t_obs, max_gap=1.0):
    """Instants of T_EVAL covered by data (outside: after the last observation or in a gap)."""
    j = np.clip(np.searchsorted(t_obs, T_EVAL), 1, len(t_obs) - 1)
    return (T_EVAL <= t_obs[-1] + 1e-9) & (t_obs[j] - t_obs[j - 1] < max_gap)


def metrics(pred_eval, pred_long, t_obs):
    """pred_*: (pos, vel, acc) at T_EVAL and at T_LONG."""
    pos, vel, acc = pred_eval
    e2 = ((pos - TRUE[:, :2]) ** 2).sum(-1)
    m = observed_mask(t_obs)
    tf, rng, h = impact(pred_long[0])
    return {"rmse": np.sqrt(e2.mean()),
            "rmse_inside": np.sqrt(e2[m].mean()),
            "rmse_outside": np.sqrt(e2[~m].mean()) if (~m).any() else np.nan,
            "residual": np.sqrt((residual_norm(vel, acc) ** 2).mean()),
            "flight_time": tf, "range": rng, "height": h}


def fit_simulator(t, p, drag="quadratic"):
    """Least squares on the simulator: estimates c, v0, angle and initial position."""
    def err(q):
        return (simulate(t, np.exp(q[0]), q[1], q[2], drag, q[3:5])[:, :2] - p).ravel()
    q = least_squares(err, [np.log(0.005 if drag == "quadratic" else 0.1), 25.0, 45.0, 0, 0],
                      x_scale=[1, 10, 10, 1, 1],
                      bounds=([-12, 1, 1, -5, -5], [3, 100, 89, 5, 5])).x
    return dict(c=np.exp(q[0]), v0=q[1], angle=q[2], pos0=q[3:5])


def drag_from_derivatives(vel, acc):
    """Drag implied by a model without physics, computed from its derivatives."""
    f = -M * np.linalg.norm(vel, axis=1, keepdims=True) * vel
    return float((f * (acc + np.array([0, G]))).sum() / (f ** 2).sum())
