# probability-distributions

Sampling from a bounded rough probability distribution with rejection sampling, naive Monte Carlo and Metropolis.
See [src/sampling/README.md](src/sampling/README.md) for details.

## Setup

```
conda env create -f environment.yml
conda activate probability-distributions
python run_sampling.py
```

Figures are written to `src/sampling/figures/`. To update an existing environment after editing
`environment.yml`: `conda env update -f environment.yml --prune`.

Use as a module (from the repo root, with `src` on the path):

```python
import sys; sys.path.insert(0, "src")
import sampling
sampling.run_all(out_dir="my_figs", seed=1)          # every experiment
sampling.run_2d("metropolis", rng, steps=(100, 1000))  # a single one
```
