"""SAMTI-style allocation (after Lee et al., J. Phys. Chem. B 2025).

Rule: each window's share of the budget is proportional to the variance of dH/dlambda *within*
the window (over all samples read), floored at 10% of the largest so no window is starved.

How it differs from Neyman: Neyman uses the uncertainty of each window's *mean* (spread across
replicates) times its weight in the integral. SAMTI uses the raw fluctuation of the samples and
ignores the integration weight. Fluctuations are largest near lambda = 0 of the vanish stage
(where the soft-core potential is stiff), so SAMTI piles time there even when those windows are
already precise.
"""
import numpy as np

from ..replay import PILOT_NS, Replay, Trace, pilot, proportional_targets, top_up

FLOOR = 0.10


def run(system, windows, reps, checkpoints, floor=FLOOR):
    env, trace = Replay(system, reps), Trace(checkpoints)
    pilot(env, windows, PILOT_NS)
    trace.record(env)
    items = [(key, k) for key in system.keys for k in windows[key]]
    cap = np.array([len(reps) * env.tape_ns(key) for key, _ in items])
    for budget in checkpoints:
        if env.spent_ns >= budget:
            continue
        var = np.array([np.var(np.concatenate([system.grad[key][k, r, :env.read_n[key][k, i]]
                                               for i, r in enumerate(env.reps)])) for key, k in items])
        var = np.maximum(var, floor * var.max())
        have = np.array([env.read_n[key][k].sum() * system.dt_ns for key, k in items])
        for (key, k), target in zip(items, proportional_targets(var, have, cap, budget)):
            top_up(env, key, k, target)
        trace.record(env)
    return trace.array(), env
