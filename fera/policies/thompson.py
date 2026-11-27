"""Thompson sampling over window noise levels.

Posterior. Given the replicate spread sigma_hat_k^2 from R replicates, and a flat prior on
log sigma^2, the posterior on the true per-ns variance is scaled-inverse-chi^2:

    sigma_k^2 | data  ~  (R - 1) sigma_hat_k^2 / X,     X ~ chi^2_{R-1}

Policy. At every step draw one sigma_k^2 for every window from its posterior, compute the variance
reduction each pull would give under that draw (see _arms.py), and pull the best. Windows whose
noise is poorly known sometimes draw a large sigma^2 and get explored; well-measured windows are
pulled only if they are genuinely important. With R = 3-4 replicates the chi^2 has 2-3 degrees of
freedom, so draws are very spread out and Thompson explores a lot.

Randomised: results are averaged over seeds (3 per replicate subset).
"""
import numpy as np

from ._arms import run_index_policy


def run(system, windows, reps, checkpoints, seed=0, step_ns=0.1):
    rng = np.random.default_rng(seed)
    dof = len(reps) - 1
    sample = lambda sig2_hat, pulls, total: sig2_hat * dof / rng.chisquare(dof, size=len(sig2_hat))
    return run_index_policy(system, windows, reps, checkpoints, sample, step_ns=step_ns)
