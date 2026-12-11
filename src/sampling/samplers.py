"""Samplers. Each returns (points of shape (k, d), weights or None)."""
import numpy as np

from .potentials import A, K0, RANGE, unnorm


def rejection(n, d, rng):
    """n uniform proposals in the box, accepted using a bound on the density."""
    prop = rng.uniform(-RANGE, RANGE, (n, d))
    bound = K0 * d * RANGE**2 + 4 * A
    acc = rng.random(n) < unnorm(prop) / bound
    return prop[acc], None


def naive_mc(n, d, rng):
    """n uniform points in the box, weighted by the unnormalized density."""
    pts = rng.uniform(-RANGE, RANGE, (n, d))
    return pts, unnorm(pts)


def metropolis(n, d, rng, step=0.5):
    """n random-walk Metropolis steps with Gaussian proposals, started at the origin."""
    x = np.zeros(d)
    fx = unnorm(x.reshape(1, d))[0]
    out = np.empty((n, d))
    for i in range(n):
        y = x + step * rng.normal(size=d)
        fy = unnorm(y.reshape(1, d))[0]
        if rng.random() < fy / fx:
            x, fx = y, fy
        out[i] = x
    return out, None


METHODS = {"rejection": rejection, "naive_mc": naive_mc, "metropolis": metropolis}
TITLES = {"rejection": "Rejection sampling", "naive_mc": "Naive Monte Carlo",
          "metropolis": "Metropolis"}
