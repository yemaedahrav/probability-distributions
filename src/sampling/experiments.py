"""Plotting and experiment drivers."""
import os

import matplotlib

matplotlib.use("Agg")
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
import matplotlib.pyplot as plt
import numpy as np

from .potentials import A, K0, K1, K2, RANGE, U1, U2, normalisation
from .samplers import METHODS, TITLES, naive_mc

STEPS = (1000, 10000, 100000)
LIM = RANGE
DEFAULT_OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
CMAP_2D = "magma_r"
COLOR_1D = "tab:blue"
FIGURE_DPI = 300
BINS_X = int(np.ceil(3 * K1 * LIM / np.pi))
BINS_Y = int(np.ceil(3 * K2 * LIM / np.pi))
BINS_1D = max(BINS_X, BINS_Y)
BINS_2D = (BINS_X, BINS_Y)


def _density_norm(d):
    max_density = (K0 * d * RANGE**2 + 4 * A) / normalisation(d)
    return Normalize(vmin=0, vmax=max_density, clip=True)


def plot_potentials(out_dir=DEFAULT_OUT):
    os.makedirs(out_dir, exist_ok=True)
    Z1, Z2 = normalisation(1), normalisation(2)
    x = np.linspace(-LIM, LIM, 2000)
    xs = np.linspace(-LIM, LIM, 300)
    X, Y = np.meshgrid(xs, xs)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(x, U1(x), color="black", lw=1.0)
    ax.set_title(
        rf"$p(x)=\frac{{16(1-x^2)+0.8(2+\cos(100x)+\sin(80x))}}{{{Z1:.4f}}}$"
    )
    fig.savefig(f"{out_dir}/target_1d.png", dpi=FIGURE_DPI, bbox_inches="tight"); plt.close(fig)

    fig = plt.figure(figsize=(9, 5))
    ax = fig.add_subplot(111, projection="3d")
    surface = ax.plot_surface(X, Y, U2(X, Y), cmap=CMAP_2D, norm=_density_norm(2))
    ax.set_title(
        rf"$p(x,y)=\frac{{16(2-x^2-y^2)+0.8(2+\cos(100x)+\sin(80y))}}{{{Z2:.4f}}}$"
    )
    fig.colorbar(surface, ax=ax, shrink=0.65, label="target density")
    fig.savefig(f"{out_dir}/target_2d.png", dpi=FIGURE_DPI, bbox_inches="tight"); plt.close(fig)


def run_1d(method, rng, steps=STEPS, out_dir=DEFAULT_OUT):
    """Histogram and point plot for one method over all step counts."""
    os.makedirs(out_dir, exist_ok=True)
    f = METHODS[method]
    Z = normalisation(1)
    x = np.linspace(-LIM, LIM, 1000)
    target_density = U1(x)
    fig, axes = plt.subplots(2, len(steps), figsize=(4.5 * len(steps), 7), squeeze=False)
    for j, n in enumerate(steps):
        pts, w = f(n, 1, rng)
        s = pts[:, 0]
        ax = axes[0, j]
        ax.hist(
            s, bins=BINS_1D, range=(-LIM, LIM), density=True, weights=w,
            color=COLOR_1D, alpha=0.8
        )
        ax.plot(x, target_density, color="black", lw=1.0)
        ax.set_title(f"{len(s):,} samples")
        ax = axes[1, j]
        if w is None:
            y = np.arange(len(s)) if method == "metropolis" else rng.random(len(s))
            ylabel = "step" if method == "metropolis" else "random jitter"
        else:
            y = w / Z
            ylabel = "target weight f(x)/Z"
        ax.scatter(s, y, s=2, alpha=0.6, color=COLOR_1D)
        if j == 0:
            ax.set_ylabel(ylabel)
        ax.set_xlim(-LIM, LIM)
    fig.suptitle(f"1D {TITLES[method]}", y=0.98)
    fig.tight_layout(rect=(0.04, 0.04, 0.96, 0.92), w_pad=2.2, h_pad=2.0)
    fig.savefig(f"{out_dir}/1d_{method}.png", dpi=FIGURE_DPI, bbox_inches="tight"); plt.close(fig)


def hist3d(ax, pts, w, bins=BINS_2D):
    h, xe, ye = np.histogram2d(pts[:, 0], pts[:, 1], bins=bins, range=[[-LIM, LIM]] * 2,
                               weights=w, density=True)
    xs, ys = np.meshgrid(xe[:-1], ye[:-1], indexing="ij")
    dx = xe[1] - xe[0]
    dy = ye[1] - ye[0]
    histogram_norm = Normalize(vmin=0, vmax=max(float(h.max()), 1e-12), clip=True)
    colors = plt.get_cmap(CMAP_2D)(histogram_norm(h.ravel()))
    ax.bar3d(xs.ravel(), ys.ravel(), np.zeros(h.size), dx, dy, h.ravel(),
             color=colors, shade=False)
    ax.set_zlabel("density", labelpad=2)


def run_2d(method, rng, steps=STEPS, out_dir=DEFAULT_OUT):
    """3D histogram and point plot for one method over all step counts."""
    os.makedirs(out_dir, exist_ok=True)
    f = METHODS[method]
    density_norm = _density_norm(2)
    k = len(steps)
    fig3 = plt.figure(figsize=(5 * k, 5))
    fig2, axes2 = plt.subplots(1, k, figsize=(5 * k, 5), squeeze=False)
    for j, n in enumerate(steps):
        pts, w = f(n, 2, rng)
        ax = fig3.add_subplot(1, k, j + 1, projection="3d")
        hist3d(ax, pts, w)
        ax.set_title(f"{len(pts):,} samples (N={n})")
        ax = axes2[0, j]
        ax.scatter(pts[:, 0], pts[:, 1], s=2, c=U2(pts[:, 0], pts[:, 1]),
                   cmap=CMAP_2D, norm=density_norm, alpha=0.6)
        ax.set_xlim(-LIM, LIM); ax.set_ylim(-LIM, LIM); ax.set_aspect("equal")
        ax.set_title(f"{len(pts):,} points (N={n})")
    fig3.suptitle(f"2D histogram — {TITLES[method]}", y=0.98)
    fig2.suptitle(f"2D points — {TITLES[method]}", y=0.98)
    mappable = ScalarMappable(norm=density_norm, cmap=CMAP_2D)
    mappable.set_array([])
    fig3.subplots_adjust(left=0.03, right=0.97, bottom=0.06, top=0.84, wspace=0.4)
    fig2.subplots_adjust(left=0.04, right=0.88, bottom=0.1, top=0.84, wspace=0.45)
    colorbar_ax = fig2.add_axes([0.92, 0.18, 0.018, 0.64])
    fig2.colorbar(mappable, cax=colorbar_ax, label="target density")
    fig3.savefig(f"{out_dir}/2d_hist_{method}.png", dpi=FIGURE_DPI, bbox_inches="tight")
    fig2.savefig(f"{out_dir}/2d_points_{method}.png", dpi=FIGURE_DPI, bbox_inches="tight")
    plt.close(fig3); plt.close(fig2)


def estimate_Z_1d(rng, steps=STEPS):
    """Naive-MC estimates of Z (1D) for each step count."""
    return {n: float(np.mean(naive_mc(n, 1, rng)[1]) * 2 * RANGE) for n in steps}


def run_all(methods=tuple(METHODS), steps=STEPS, out_dir=DEFAULT_OUT, seed=0):
    """Rerun every experiment; returns {'Z1', 'Z2', 'Z1_naive_mc'}."""
    rng = np.random.default_rng(seed)
    plot_potentials(out_dir)
    for m in methods:
        run_1d(m, rng, steps, out_dir)
    for m in methods:
        run_2d(m, rng, steps, out_dir)
    return {"Z1": normalisation(1), "Z2": normalisation(2), "Z1_naive_mc": estimate_Z_1d(rng, steps)}
