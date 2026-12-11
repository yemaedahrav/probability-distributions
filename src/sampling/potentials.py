"""Bounded rough target densities."""
from functools import lru_cache

import numpy as np
from scipy import integrate

A, K1, K2 = 0.8, 100.0, 80.0
K0 = 16.0
RANGE = 1.0


def _raw1(x):
    x = np.asarray(x)
    values = K0 * (RANGE**2 - x**2) + A * (2 + np.cos(K1 * x) + np.sin(K2 * x))
    return np.where(np.abs(x) <= RANGE, values, 0.0)


def _raw2(x, y):
    x, y = np.asarray(x), np.asarray(y)
    values = K0 * (2 * RANGE**2 - x**2 - y**2) + A * (2 + np.cos(K1 * x) + np.sin(K2 * y))
    return np.where((np.abs(x) <= RANGE) & (np.abs(y) <= RANGE), values, 0.0)


def U1(x):
    """Normalized 1D PDF, zero outside [-RANGE, RANGE]."""
    return _raw1(x) / normalisation(1)


def U2(x, y):
    """Normalized 2D PDF, zero outside [-RANGE, RANGE]²."""
    return _raw2(x, y) / normalisation(2)


def unnorm(p):
    """Unnormalized density for points of shape (n, d), d in {1, 2}."""
    return _raw1(p[:, 0]) if p.shape[1] == 1 else _raw2(p[:, 0], p[:, 1])


def normalisation(d):
    """Integral of the unnormalized density over [-RANGE, RANGE]^d."""
    if d == 1:
        return integrate.quad(_raw1, -RANGE, RANGE, limit=200)[0]
    if d == 2:
        return integrate.dblquad(lambda y, x: _raw2(x, y), -RANGE, RANGE, -RANGE, RANGE)[0]
    raise ValueError("dimension must be 1 or 2")
