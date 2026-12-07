"""Uniform allocation: the baseline every adaptive policy has to beat.

Rule: at budget B, every tape the policy uses gets the same prefix, B / (number of tapes).
It ignores what it reads, so it never wastes time chasing noise in its own estimates, but it
also cannot notice that some windows matter far more than others.

Run on two grids: the dense 39-window vanish grid ("dense") and a3fe's default 20 ("a3fe"). On a
fixed budget the coarser grid reads every tape almost twice as deep.
"""
from ..replay import Replay, Trace


def run(system, windows, reps, checkpoints, runs=None):
    """runs: use only the first `runs` of the replicates (fewer runs, each read deeper)."""
    reps = list(reps)[:int(runs)] if runs else reps
    env, trace = Replay(system, reps), Trace(checkpoints)
    n_tapes = sum(len(w) for w in windows.values()) * len(reps)
    for budget in checkpoints:
        per_tape = budget / n_tapes
        for key in system.keys:
            for k in windows[key]:
                for ri in range(len(reps)):
                    have = env.read_n[key][k, ri] * system.dt_ns
                    if per_tape > have:
                        env.read(key, k, ri, per_tape - have)
        trace.record(env)
    return trace.array(), env
