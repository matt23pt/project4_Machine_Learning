"""Projectile simulator with quadratic drag and generation of observations.

Direct use:  python simulate_projectile.py   ->  saves the data in data/
"""
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

G = 9.81          # gravity (m/s^2)
M = 1.0           # mass (kg)
C = 0.02          # true drag coefficient (kg/m)
V0 = 30.0         # initial speed (m/s)
ANGLE = 55.0      # launch angle (degrees)
T_MAX = 5.0       # time horizon seen by all models (s)

# Regimes: number of points, observed window, gap without data, noise sigma (m)
REGIMES = {
    "dense_clean":     dict(n=100, window=(0.0, 1.0), gap=None, sigma=0.0),
    "sparse_noisy":    dict(n=12, window=(0.0, 1.0), gap=None, sigma=0.5),
    "central_gap":     dict(n=14, window=(0.0, 1.0), gap=(0.25, 0.75), sigma=0.3),
    "early_window":    dict(n=15, window=(0.0, 0.40), gap=None, sigma=0.2),
}   # window and gap are fractions of the true time of flight


def rhs(t, z, c=C, drag="quadratic"):
    """Equations of motion for z = [x, y, vx, vy]."""
    _, _, vx, vy = z
    k = c / M * (np.hypot(vx, vy) if drag == "quadratic" else 1.0)
    return [vx, vy, -k * vx, -G - k * vy]


def simulate(t, c=C, v0=V0, angle=ANGLE, drag="quadratic", pos0=(0.0, 0.0)):
    """Reference trajectory at times t. Returns an array (len(t), 4)."""
    a = np.deg2rad(angle)
    z0 = [*pos0, v0 * np.cos(a), v0 * np.sin(a)]
    t = np.asarray(t, float)
    sol = solve_ivp(rhs, (0, max(t.max(), 1e-6)), z0, args=(c, drag), dense_output=True,
                    rtol=1e-9, atol=1e-9)
    return sol.sol(t).T


def flight_time(**kw):
    """Instant at which the projectile returns to the ground."""
    return brentq(lambda s: simulate([s], **kw)[0, 1], 0.5, 10.0)


def observe(regime, seed, sigma=None):
    """Observations (t, positions) of a regime. sigma overrides the noise level."""
    r = REGIMES[regime]
    T = flight_time()
    a, b = r["window"]
    if r["gap"] is None:
        t = np.linspace(a * T, b * T, r["n"])
    else:
        n1 = r["n"] // 2
        t = np.r_[np.linspace(a * T, r["gap"][0] * T, n1),
                  np.linspace(r["gap"][1] * T, b * T, r["n"] - n1)]
    s = r["sigma"] if sigma is None else sigma
    noise = np.random.default_rng(seed).normal(0, 1, (len(t), 2))
    return t, simulate(t)[:, :2] + s * noise


if __name__ == "__main__":
    out = Path("data")
    out.mkdir(exist_ok=True)
    t = np.linspace(0, flight_time(), 400)
    np.savetxt(out / "true_trajectory.csv", np.c_[t, simulate(t)], delimiter=",",
               header="t,x,y,vx,vy", comments="")
    for name in REGIMES:
        to, po = observe(name, seed=0)
        np.savetxt(out / f"obs_{name}.csv", np.c_[to, po], delimiter=",",
                   header="t,x,y", comments="")
    print(f"Time of flight {t[-1]:.2f} s, range {simulate(t)[-1, 0]:.2f} m. Data in {out}/")
