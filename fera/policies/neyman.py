"""Neyman allocation: the variance-optimal split if each window's noise were known.

Model. With TI-style weights, dG = sum_k w_k g_k, where g_k is window k's mean dH/dlambda. After
T_k ns its variance is s_k^2 / T_k. Minimising

    Var(dG) = sum_k w_k^2 s_k^2 / T_k      subject to  sum_k T_k = B

with a Lagrange multiplier gives T_k proportional to w_k s_k (the classic Neyman allocation from
stratified sampling). Windows that carry more of the integral (large w_k) or are noisier (large
s_k) get more time.

Policy. Read a short pilot of every tape, estimate (w_k, s_k) from it, and at each checkpoint
budget re-split the total in proportion to the current w_k s_k (water-filling around windows that
have run out of tape). Time is allocated jointly across both legs and all stages, so the policy
can move time from the free leg to the bound leg if that is where the noise is.

Assumption to keep in mind: the only error is variance. A window whose mean is still drifting
(bias) looks no worse to this policy than a well-equilibrated one.
"""
import numpy as np

from ..replay import PILOT_NS, Replay, Trace, pilot, proportional_targets, top_up, window_stats


def run(system, windows, reps, checkpoints):
    env, trace = Replay(system, reps), Trace(checkpoints)
    pilot(env, windows, PILOT_NS)
    trace.record(env)
    items = [(key, k) for key in system.keys for k in windows[key]]
    cap = np.array([len(reps) * env.tape_ns(key) for key, _ in items])
    for budget in checkpoints:
        if env.spent_ns >= budget:
            continue
        score, have = [], []
        for key in system.keys:
            w, s, T = window_stats(env, key, windows[key])
            score.append(w * s)
            have.append(T)
        targets = proportional_targets(np.concatenate(score), np.concatenate(have), cap, budget)
        for (key, k), target in zip(items, targets):
            top_up(env, key, k, target)
        trace.record(env)
    return trace.array(), env
