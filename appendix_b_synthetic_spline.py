"""Appendix B (revised): synthetic single-spline illustration of Eqs. (9)-(10).

Protocol (as written in the revised Appendix B):
  * cubic B-spline on [-1.5, 1.5], M = 8 interior knots, boundary knots fixed at +/-1.5
  * target f(x) = sin(3x) + 0.4*sign(x)*x^2, least-squares fit
  * synthetic drift |V(x)| = A * exp(-x^2 / (2*0.3^2)),  A in {0, 0.5, 1.0, 1.5, 2.0}
  * because Q_g is learned, the training dynamics are not simulated; instead the interior knots are
    placed at the equidistributed positions of a knot density proportional to 1 + |V(x)|, i.e. the
    configuration DASG is intended to approach (more knots where drift is high)
  * window W = [-0.15, 0.15]; report min spacing, max error after refit,
    local Lipschitz with coefficients fixed (fixed-grid fit) and refit, and max|f'| in W.

Run:  python appendix_b_synthetic_spline.py
Authors: adapt the surrogate rule if the network's behaviour suggests a different one, and
report the printed table as Table B1. Requires numpy and scipy only.
"""
import numpy as np
from scipy.interpolate import make_lsq_spline, BSpline

K = 3                      # cubic
LO, HI = -1.5, 1.5
M = 8
WIN = (-0.15, 0.15)
rng = np.random.default_rng(0)

f = lambda x: np.sin(3 * x) + 0.4 * np.sign(x) * x ** 2
fprime = lambda x: 3 * np.cos(3 * x) + 0.8 * np.abs(x)
xfit = np.linspace(LO, HI, 4001)


def full_knots(interior):
    return np.r_[[LO] * (K + 1), np.sort(interior), [HI] * (K + 1)]


def fit(interior):
    t = full_knots(interior)
    return make_lsq_spline(xfit, f(xfit), t, k=K)


def spacing(interior):
    t = np.r_[LO, interior, HI]
    return (t[2:] - t[:-2]) / 2.0          # h_i = (t_{i+1} - t_{i-1}) / 2


def displace(interior, A):
    xs = np.linspace(LO, HI, 20001)
    dens = 1.0 + A * np.exp(-xs ** 2 / (2 * 0.3 ** 2))
    cdf = np.cumsum(dens); cdf = (cdf - cdf[0]) / (cdf[-1] - cdf[0])
    u = np.linspace(0, 1, M + 2)[1:-1]
    return np.interp(u, cdf, xs)


def lipschitz(spl, n_pairs=500, seed=0):
    r = np.random.default_rng(seed)
    a = r.uniform(*WIN, n_pairs); b = r.uniform(*WIN, n_pairs)
    keep = np.abs(a - b) > 1e-6
    a, b = a[keep], b[keep]
    return np.max(np.abs(spl(a) - spl(b)) / np.abs(a - b))


t0 = np.linspace(LO, HI, M + 2)[1:-1]
spl0 = fit(t0)
xw = np.linspace(*WIN, 2001)
ref = np.max(np.abs(fprime(xw)))

print(f"{'|V|inf':>7} {'min spacing(W)':>15} {'max err refit':>14} {'L coef fixed':>13} {'L refit':>9} {'max|f`|':>8}")
for A in [0.0, 0.5, 1.0, 1.5, 2.0]:
    t = displace(t0, A)
    allk = np.r_[LO, t, HI]
    inwin = np.diff(allk)[(allk[:-1] < WIN[1]) & (allk[1:] > WIN[0])]
    spl_refit = fit(t)
    # coefficients held at the fixed-grid fit, evaluated on the displaced knots
    spl_fixedc = BSpline(full_knots(t), spl0.c, K)
    err = np.max(np.abs(f(xw) - spl_refit(xw)))
    print(f"{A:7.1f} {inwin.min():15.4f} {err:14.2e} {lipschitz(spl_fixedc):13.3f} {lipschitz(spl_refit):9.3f} {ref:8.3f}")
