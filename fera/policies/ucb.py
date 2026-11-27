"""Upper-confidence-bound allocation, plain and drift-aware.

Why not the textbook chi^2 upper bound? The natural optimistic estimate is the upper quantile of
the scaled-inverse-chi^2 posterior (thompson.py):

    sigma_k^2(UCB) = (R - 1) sigma_hat_k^2 / chi^2_{R-1}.ppf(1 - conf)

But every window has the same R replicates, so this multiplies *every* arm's index by the same
constant. The argmax never changes and "UCB" collapses to the greedy policy for every confidence
level. (This happened in the first version of this project; the notebook shows it.)

What is used instead: a UCB1-style bonus that shrinks as an arm is pulled,

    sigma_k^2(UCB) = sigma_hat_k^2 * (1 + c sqrt(ln N / n_k))

n_k = pulls of window k (the pilot counts as one), N = pulls so far over all windows. Rarely
pulled windows are treated as possibly noisier than they look; c sets how much.

Drift-aware variant (drift=True). Variance is not the only error: if a window is still relaxing
from its starting structure, its running mean is biased. Let d_k = (mean of the second half of
what has been read) - (mean of the first half), pooled over replicates. Under pure noise
E[d_k^2] = 4 sigma_k^2 / T_k, so b_k^2 = max(0, d_k^2 - 4 sigma_hat_k^2 / T_k) is the drift that
noise cannot explain. Modelling the running mean's remaining bias as ~ b_k / 2, decaying like 1/T,
a pull also removes w_k^2 (b_k^2 / 4)(1 - (T / (T + R step))^2), which is added to the index.
"""
import numpy as np

from ._arms import run_index_policy


def run(system, windows, reps, checkpoints, c=1.0, drift=False, step_ns=0.1):
    bonus = lambda sig2_hat, pulls, total: sig2_hat * (1 + c * np.sqrt(np.log(total) / pulls))
    return run_index_policy(system, windows, reps, checkpoints, bonus, drift=drift, step_ns=step_ns)


def run_drift(system, windows, reps, checkpoints, c=1.0, step_ns=0.1):
    return run(system, windows, reps, checkpoints, c=c, drift=True, step_ns=step_ns)
