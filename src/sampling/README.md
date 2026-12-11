# Sampling rough PDF functions

Samples from rough bounded probability density functions

## PDFs

| Dim | Unnormalized density inside the box |
|-----|---------|
| 1D  | `f1(x) = 16(1 - x²) + 0.8 (2 + cos 100x + sin 80x)` |
| 2D  | `f2(x, y) = 16(2 - x² - y²) + 0.8 (2 + cos 100x + sin 80y)` |

Both densities are zero outside `[-1, 1]^d`. The inverted quadratic gives a
bell-shaped envelope, with smaller, sharper ripples. Both terms are non-negative
inside the box. The functions `U1` and `U2` return normalized densities:

```
U(r) = f(r) / Z,   Z = ∫ f(r) dr
```

`Z` is computed numerically with `scipy.integrate` over the range [-1, 1]

The functions are chosen such that they are not symmetric which makes it more difficult to estimate or learn them. 

## Methods

- **Rejection sampling** – `N` uniform proposals in `[-1, 1]^d`, accepted with probability
  `f(r)/(16d + 3.2)`, using an upper bound on the unnormalized density.
- **Naive Monte Carlo** – `N` uniform points in `[-1, 1]^d`, each weighted by `f(r)`. It yields
  weighted samples: the histograms are weight-histograms, and the mean weight × box volume estimates `Z`
  (the 1D estimate is printed).
- **Metropolis** – random-walk Metropolis, Gaussian step σ = 0.5, started at the origin, `N` steps
  (no burn-in discarded, so small `N` shows the start-up transient). The 1D point plot is position vs. step.

### Sampling

Naive Monte Carlo draws points uniformly, so it weights each point by `f(r)` to represent the target
density. Rejection and Metropolis already produce points distributed according to the target, so their
samples are counted equally; weighting them by `f(r)` again would over-represent high-density regions.

The 1D plots use a black target-density curve with a single standard Matplotlib blue for histograms
and points. Figures are saved at 300 DPI.
In 2D point plots, colors show normalized target density. The 2D histograms use the reversed
`magma` palette scaled within each panel, where darker colors indicate higher bin density.
Each 2D panel heading shows the actual sample/point count, followed by the requested `N` in parentheses.

The bottom 1D row uses different vertical axes by method: naive Monte Carlo shows target weight
`f(x)/Z`, rejection uses random jitter to separate points visually, and Metropolis shows step index.
Histogram bin widths are at most one-third of the ripple period: about `0.0208` in 1D and
`0.0208 × 0.0260` in 2D (`x × y`).

The target distribution stays the same as `N` changes; each histogram is only a finite-sample estimate,
so bin heights fluctuate, especially for smaller `N`. More samples generally make the histogram more
representative. Each method is run with `N = 1000, 10000, 100000`. The RNG is seeded (`default_rng(0)`).

## Run

```
pip install numpy scipy matplotlib
python run_sampling.py [--out DIR] [--seed N] [--methods ...]   # from the repo root
```

Figures are written to `src/sampling/figures/` (~8 s total).

## Output

| File | Content |
|------|---------|
| `target_1d.png`, `target_2d.png` | Normalized `U` only (1D curve, 2D surface) |
| `1d_<method>.png` | histogram with target curve (96 bins) and points, for the three `N` |
| `2d_hist_<method>.png` | 2D histogram (96×77 bins on `[-1, 1]²`) for the three `N` |
| `2d_points_<method>.png` | density-colored scatter of all points, for the three `N` |

`<method>` is `rejection`, `naive_mc` or `metropolis`.
