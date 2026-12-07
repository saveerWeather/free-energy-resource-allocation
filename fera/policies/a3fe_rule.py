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

a3fe's equilibration loop is included (run_one(equil=True)), calling a3fe's own
check_equil_multiwindow_paired_t on the recorded data (see _upstream.py). Not reproduced: its
lambda-spacing optimisation (the recorded grid is fixed).
"""
import numpy as np

from ..estimators import trapezoid_weights
from ..replay import Replay, pilot, window_stats

C_VALUES = np.geomspace(3e-2, 3e-7, 14)      # big C = little sampling


def _efficiency_loop(system, env, key, idx, C, reps, max_rounds=60):
    """a3fe's _run_loop_adaptive_efficiency for one stage at runtime constant C."""
    for _ in range(max_rounds):
        w, s_, T = window_stats(env, key, idx)
        sigma = w * s_
        pad = np.pad(sigma, 1, mode="edge")
        target = ((pad[:-2] + pad[1:-1] + pad[2:]) / 3) / np.sqrt(C)
        extended = False
        for j, k in enumerate(idx):
            if T[j] < target[j]:
                add = min(target[j] - T[j], T[j])
                per_rep = np.ceil(add / len(reps) / 0.1 - 1e-9) * 0.1
                before = env.read_n[key][k].sum()
                for ri in range(len(reps)):
                    env.read(key, k, ri, per_rep)
                extended |= env.read_n[key][k].sum() > before
        if not extended:
            return


def run_one(system, C, reps, windows=None, t0=0.2, equil=True, max_equil_rounds=8):
    """One a3fe run at runtime constant C. Returns (ns spent, dG estimate, env, start).

    equil=True adds a3fe's _run_loop_adaptive_equilibration_multiwindow, per stage: after the
    efficiency loop, run a3fe's own check_equil_multiwindow_paired_t (called directly, see
    _upstream.py); if it fails, quarter that stage's runtime constant and run the efficiency loop
    again. The estimate then discards each run's detected equilibration fraction."""
    from . import _upstream
    from .otf import estimate as start_estimate
    windows = system.a3fe if windows is None else windows
    env = Replay(system, reps)
    pilot(env, windows, t0)
    start = {key: np.zeros_like(env.read_n[key]) for key in system.keys}
    use_check = equil and _upstream.available()
    for key in system.keys:
        idx, Ck = windows[key], C
        _efficiency_loop(system, env, key, idx, Ck, reps)
        if not use_check:
            continue
        w = trapezoid_weights(system.lams[key][idx])
        for _ in range(max_equil_rounds):
            ok, frac = _upstream.a3fe_paired_t(system, env, key, idx, w)
            if ok:
                for k in idx:     # a3fe: equil time = frac x run 1's time, discarded from every run
                    start[key][k, :] = int(round(frac * env.read_n[key][k, 0]))
                break
            before = env.spent_ns
            Ck /= 4
            _efficiency_loop(system, env, key, idx, Ck, reps)
            if env.spent_ns == before:   # out of tape: nothing more a3fe could run
                break
    est = start_estimate(env, windows, start) if use_check else env.estimate()
    return env.spent_ns, est, env, start


def run(system, windows, reps, checkpoints, C_values=C_VALUES):
    """Sweep C; returns the (spend, estimate) points sorted by spend (checkpoints unused)."""
    rows = [run_one(system, C, reps, windows)[:2] for C in C_values]
    return np.array(sorted(rows), float), None
