"""Shared machinery for the bandit policies (thompson.py, ucb.py).

Framing. Every (leg, stage, window) is an arm. Pulling arm k reads `step_ns` more of each
replicate's tape for that window. The reward of a pull is how much it is expected to shrink the
variance of dG_bind:

    Var contribution of window k  =  w_k^2 sigma_k^2 / T_k
    gain(pull k)                  =  w_k^2 sigma_k^2 (1/T_k - 1/(T_k + R step))

w_k is the trapezoid weight on the policy's grid, T_k the total ns read so far (all replicates),
sigma_k^2 the per-ns variance of the window mean. sigma_k^2 is unknown; it is estimated from the
spread of the R replicate means, sigma_hat_k^2 = Var_r(mean_r) * t (t = ns per replicate). This
is the quantity the bandits are uncertain about: with R replicates,
(R - 1) sigma_hat^2 / sigma^2 ~ chi^2_{R-1}, so with R = 3 or 4 the estimate is very rough.

Unlike a textbook bandit, rewards are not observed directly and pulling an arm changes the arm's
own future reward (diminishing returns in 1/T). The bandits here are "index policies" that use
the posterior over sigma_k^2 to decide where the next increment of time is most valuable.
"""
import numpy as np

from ..estimators import trapezoid_weights


class Arms:
    """Fast per-window statistics from cumulative sums. Assumes all replicates of a window are
    always read together (true for every bandit policy here)."""

    def __init__(self, env, windows):
        self.env, self.s, self.windows = env, env.s, windows
        R = len(env.reps)
        self.cs = {k: np.concatenate([np.zeros((env.s.grad[k].shape[0], R, 1)),
                                      np.cumsum(env.s.grad[k][:, env.reps], axis=2)], axis=2)
                   for k in env.s.keys}
        self.w = {k: trapezoid_weights(env.s.lams[k][windows[k]]) for k in env.s.keys}

    def stats(self, key):
        """For the windows of `key`: samples read per replicate n, sigma_hat^2 per ns, and the drift
        d = (mean of the second half of what was read) - (mean of the first half), pooled."""
        idx = self.windows[key]
        n = self.env.read_n[key][idx, 0]
        cs = self.cs[key][idx]
        ar = np.arange(len(idx))
        tot = cs[ar, :, n]                                   # (K, R) sums of what was read
        mean = tot / np.maximum(n, 1)[:, None]
        sig2 = mean.var(axis=1, ddof=1) * n * self.s.dt_ns
        h = n // 2
        first = cs[ar, :, h] / np.maximum(h, 1)[:, None]
        second = (tot - cs[ar, :, h]) / np.maximum(n - h, 1)[:, None]
        return n, np.maximum(sig2, 1e-12), (second - first).mean(axis=1)


def variance_gain(w, sig2, T, dT):
    """Expected drop in w^2 sigma^2 / T from reading dT more ns."""
    return w ** 2 * sig2 * (1 / T - 1 / (T + dT))


def drift_gain(w, sig2_hat, d, T, dT):
    """Expected drop in squared bias from reading dT more ns (see ucb.py)."""
    b2 = np.maximum(0.0, d ** 2 - 4 * sig2_hat / T)          # drift in excess of what noise explains
    return w ** 2 * (b2 / 4) * (1 - (T / (T + dT)) ** 2)


def run_index_policy(system, windows, reps, checkpoints, sig2_fn, drift=False, step_ns=0.1):
    """Generic loop: pilot every window, then repeatedly pull the arm with the largest index.
    `sig2_fn(sig2_hat, pulls, total_pulls)` turns the point estimate into the policy's optimistic
    (UCB) or sampled (Thompson) value."""
    from ..replay import PILOT_NS, Replay, Trace, pilot
    env, trace = Replay(system, reps), Trace(checkpoints)
    pilot(env, windows, PILOT_NS)
    trace.record(env)
    arms, R = Arms(env, windows), len(reps)
    step_n = int(round(step_ns / system.dt_ns))
    n0 = {key: env.read_n[key][windows[key], 0].copy() for key in system.keys}
    while not trace.done:
        pulls = {key: 1 + (env.read_n[key][windows[key], 0] - n0[key]) / step_n for key in system.keys}
        total = sum(p.sum() for p in pulls.values())
        best = None
        for key in system.keys:
            n, sig2_hat, d = arms.stats(key)
            T = R * n * system.dt_ns
            gain = variance_gain(arms.w[key], sig2_fn(sig2_hat, pulls[key], total), T, R * step_ns)
            if drift:
                gain = gain + drift_gain(arms.w[key], sig2_hat, d, T, R * step_ns)
            gain[n + step_n > system.T[key]] = -np.inf      # no tape left
            j = int(np.argmax(gain))
            if np.isfinite(gain[j]) and (best is None or gain[j] > best[0]):
                best = (gain[j], key, windows[key][j])
        if best is None:
            break
        _, key, k = best
        for ri in range(R):
            env.read(key, k, ri, step_ns)
        trace.record(env)
    return trace.array(), env
