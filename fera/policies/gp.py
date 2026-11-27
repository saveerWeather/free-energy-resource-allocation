"""Gaussian-process policy: share information between neighbouring windows.

Model. For each stage, f(lambda) = <dH/dlambda> is given a GP prior with an RBF kernel
(length scale ell, amplitude amp; standardised units). Each read window is a noisy observation of
f at its lambda, with noise variance s_k^2 / T_k (from window_stats). The quantity we care about
is the stage integral I = integral_0^1 f, and because I is a linear functional of a GP its
posterior variance has a closed form (computed on a fine 201-point grid):

    Var[I | data] = q' K_ff q  -  (K_xf q)' (K_xx + N)^-1 (K_xf q)

Policy. Greedy one-step lookahead: for every candidate window, compute how much Var[I] would drop
if that window got `step_ns` more per replicate, and read the best one (summed over stages, so
time flows to whichever stage's integral is most uncertain). Hyperparameters are refit by
maximum marginal likelihood on a small grid every `refit_every` steps.

Two variants:
  * dense candidates (start_every=4): pilot every 4th dense window; unread windows are candidates
    too, so the GP can decide to open new windows where the curve is poorly resolved.
  * fixed grid (start_every=None): every window of the given grid is piloted and only those are
    candidates (run on a3fe's grid, where MBAR does not need extra windows).

Caveat: the GP targets the variance of a *TI-style* integral, while the final estimate uses
MBAR for most stages. That mismatch is one reason it can misallocate.
"""
import numpy as np

from ..estimators import trapezoid_weights
from ..replay import PILOT_NS, Replay, Trace, pilot, window_stats

FINE = np.linspace(0, 1, 201)
Q_FINE = trapezoid_weights(FINE)
ELLS = [0.03, 0.05, 0.08, 0.12, 0.2, 0.3]
AMPS = [0.3, 1.0, 3.0]


def rbf(a, b, ell, amp):
    return amp * np.exp(-0.5 * (a[:, None] - b[None, :]) ** 2 / ell ** 2)


def fit_hyper(x, y, noise):
    """(ell, amp) maximising the GP marginal likelihood of standardised data y at x."""
    best = None
    for ell in ELLS:
        for amp in AMPS:
            K = rbf(x, x, ell, amp) + np.diag(noise) + 1e-8 * np.eye(len(x))
            try:
                L = np.linalg.cholesky(K)
            except np.linalg.LinAlgError:
                continue
            alpha = np.linalg.solve(L.T, np.linalg.solve(L, y))
            nll = 0.5 * y @ alpha + np.log(np.diag(L)).sum()
            if best is None or nll < best[0]:
                best = (nll, ell, amp)
    return best[1], best[2]


def integral_var(x, noise, ell, amp):
    """Posterior variance of integral_0^1 f given noisy observations at x (standardised units)."""
    K = rbf(x, x, ell, amp) + np.diag(noise) + 1e-8 * np.eye(len(x))
    kq = rbf(x, FINE, ell, amp) @ Q_FINE
    prior = Q_FINE @ rbf(FINE, FINE, ell, amp) @ Q_FINE
    return prior - kq @ np.linalg.solve(K, kq)


def run(system, windows, reps, checkpoints, start_every=None, step_ns=0.1, refit_every=10):
    env, trace = Replay(system, reps), Trace(checkpoints)
    if start_every is None:
        start = windows
    else:
        start = {key: np.unique(np.r_[w[::start_every], w[-1]]) for key, w in windows.items()}
    pilot(env, start, PILOT_NS)
    trace.record(env)
    R, hyper, it = len(reps), {}, 0
    while not trace.done:
        best = None
        for key in system.keys:
            cand = np.asarray(windows[key])
            lam = system.lams[key][cand]
            is_read = env.read_n[key][cand].sum(axis=1) > 0
            pos = np.where(is_read)[0]                       # positions (in cand) of read windows
            _, s_all, T_all = window_stats(env, key, cand)
            g = np.nanmean(env.rep_means(key)[cand][is_read], axis=1)
            mu, sd = g.mean(), g.std() + 1e-9
            y = (g - mu) / sd
            s_std = np.maximum(s_all, 1e-6) / sd
            noise = s_std[pos] ** 2 / T_all[pos]
            x = lam[pos]
            if key not in hyper or it % refit_every == 0:
                hyper[key] = fit_hyper(x, y, noise)
            ell, amp = hyper[key]
            base = integral_var(x, noise, ell, amp)
            for j, k in enumerate(cand):
                if env.exhausted(key, k):
                    continue
                if is_read[j]:
                    jj = int(np.searchsorted(pos, j))
                    n2 = noise.copy()
                    n2[jj] = s_std[j] ** 2 / (T_all[j] + step_ns * R)
                    v = integral_var(x, n2, ell, amp)
                else:                                        # guess its noise from the nearest read window
                    near = pos[np.argmin(np.abs(x - lam[j]))]
                    v = integral_var(np.r_[x, lam[j]], np.r_[noise, s_std[near] ** 2 / (step_ns * R)], ell, amp)
                gain = (base - v) * sd ** 2
                if best is None or gain > best[0]:
                    best = (gain, key, k)
        if best is None:
            break
        _, key, k = best
        for ri in range(R):
            env.read(key, k, ri, step_ns)
        it += 1
        trace.record(env)
    return trace.array(), env
