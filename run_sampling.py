"""Helper script: run all sampling experiments using the `sampling` package.
Usage: python run_sampling.py [--out DIR] [--seed N] [--methods rejection naive_mc metropolis]
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

import sampling


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default=sampling.DEFAULT_OUT)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--methods", nargs="+", default=list(sampling.METHODS),
                   choices=list(sampling.METHODS))
    a = p.parse_args()
    res = sampling.run_all(methods=a.methods, out_dir=a.out, seed=a.seed)
    print(res)


if __name__ == "__main__":
    main()
