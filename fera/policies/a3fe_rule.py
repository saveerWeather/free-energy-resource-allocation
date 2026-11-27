"""a3fe's adaptive allocation rule, re-implemented from a3fe 0.5.0's source
(`_run_loop_adaptive_efficiency`; Clark et al., J. Chem. Theory Comput. 2024).

a3fe does not take a budget. It takes a "runtime constant" C and keeps extending windows until
each has run long enough for its share of the uncertainty:

  1. Run every window of its 20-window grid for t0 = 0.2 ns per replicate.
  2. For each window compute sigma_k = w_k * s_k (weight x noise per sqrt(ns), as in Neyman),
     smoothed over each window and its two neighbours.
  3. Target total time T*_k = sigma_k / sqrt(C). Any window below its target is extended, all
     replicates together, by at most doubling its current time, rounded up to 0.1 ns per replicate.
  4. Repeat until no window is below target.

Since T*_k is proportional to sigma_k, the end state is Neyman-like. The difference is the
smoothing, the "at most double" step, and that the total spend is an outcome of C rather than a
budget. To trace an error-vs-budget curve we sweep C: each C gives one (spend, estimate) point.

Not reproduced here: a3fe's own equilibration detection and its lambda-spacing optimisation.
"""
import numpy as np

from ..replay import Replay, pilot, window_stats

C_VALUES = np.geomspace(3e-2, 3e-7, 14)      # big C = little sampling


def run_one(system, C, reps, windows=None, t0=0.2, max_rounds=60):
    """One a3fe run at runtime constant C. Returns (ns spent, dG estimate, env)."""
    windows = system.a3fe if windows is None else windows
    env = Replay(system, reps)
    pilot(env, windows, t0)
    for _ in range(max_rounds):
        extended = False
        for key in system.keys:
            w, s, T = window_stats(env, key, windows[key])
            sigma = w * s
            pad = np.pad(sigma, 1, mode="edge")
            target = ((pad[:-2] + pad[1:-1] + pad[2:]) / 3) / np.sqrt(C)
            for j, k in enumerate(windows[key]):
                if T[j] < target[j]:
                    add = min(target[j] - T[j], T[j])
                    per_rep = np.ceil(add / len(reps) / 0.1 - 1e-9) * 0.1
                    before = env.read_n[key][k].sum()
                    for ri in range(len(reps)):
                        env.read(key, k, ri, per_rep)
                    extended |= env.read_n[key][k].sum() > before
        if not extended:
            break
    return env.spent_ns, env.estimate(), env


def run(system, windows, reps, checkpoints, C_values=C_VALUES):
    """Sweep C; returns the (spend, estimate) points sorted by spend (checkpoints unused)."""
    rows = [run_one(system, C, reps, windows)[:2] for C in C_values]
    return np.array(sorted(rows), float), None
