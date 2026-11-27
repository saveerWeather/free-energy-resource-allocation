"""Checks on the recorded data and on the estimators, used by the notebook, figures and tests.

    finite_difference_check   are the stored cross-energies consistent with dH/dlambda?
    correlation_times         how correlated are successive samples (is the MBAR stride safe)?
    neighbour_overlaps        MBAR overlap between adjacent windows of each stage
    ti_vs_mbar                both estimators on every stage, all data
    discharge_ti_error        how much TI's straight lines cost on the 5-window discharge grids
    prefix_curve              dG_bind using only the first t ns of every tape (convergence / drift)
    discard_curve             dG_bind after throwing away the first t ns of every tape (burn-in)
    slice_curve               dG_bind from equal-length slices [t, t + width) of every tape
    equilibration_times       pymbar's automatic equilibration detection on every tape
"""
import contextlib
import io

import numpy as np

with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
    from pymbar import timeseries

from .estimators import trapezoid_weights


def finite_difference_check(s, key):
    """For interior windows k: mean of (u(lam_{k+1}) - u(lam_{k-1})) / (lam_{k+1} - lam_{k-1}) over
    window k's samples, against the recorded mean dH/dlambda. If the energy columns were mislabelled
    or misordered these would disagree badly. Returns (finite differences, recorded means)."""
    lam, g, u = s.lams[key], s.grad[key], s.ukl[key]
    fd = [((u[k, :, :, k + 1] - u[k, :, :, k - 1]).astype(float) / (lam[k + 1] - lam[k - 1])).mean()
          for k in range(1, len(lam) - 1)]
    return np.array(fd), g[1:-1].mean(axis=(1, 2))


def correlation_times(s, key, every=1):
    """Statistical inefficiency of dH/dlambda (in ns) for windows 0, every, 2*every, ... x replicates.
    g samples ~ one independent sample; MBAR's stride should be >= the typical g."""
    K = len(s.lams[key])
    return np.array([timeseries.statistical_inefficiency(s.grad[key][k, r]) * s.dt_ns
                     for k in range(0, K, every) for r in range(s.R)])


def neighbour_overlaps(s, key, windows=None):
    """O[k, k+1] of the MBAR overlap matrix for each adjacent pair (all data)."""
    O = s.overlap(key, windows)
    return np.array([O[i, i + 1] for i in range(len(O) - 1)])


def ti_vs_mbar(s, key):
    """(TI, MBAR) for one stage, dense grid, every sample of every replicate."""
    full = s.full_reads(range(s.R))[key]
    reps = list(range(s.R))
    return s.ti_key(key, s.dense[key], full, reps), s.mbar_key(key, s.dense[key], full, reps)


def discharge_ti_error(s, key):
    """TI on the 5 recorded windows vs on 3 of them (0, middle, 1). For a smooth curve the trapezoid
    error shrinks ~4x when the spacing halves, so (TI5 - TI3) / 3 estimates TI5's own error.
    Also returns the integral of a cubic fitted through the 5 window means."""
    lam, g = s.lams[key], s.grad[key].mean(axis=(1, 2))
    t5 = trapezoid_weights(lam) @ g
    i3 = [0, len(lam) // 2, len(lam) - 1]
    t3 = trapezoid_weights(lam[i3]) @ g[i3]
    P = np.polyint(np.polyfit(lam, g, 3))
    return {"TI5": t5, "TI3": t3, "TI5_error_est": (t5 - t3) / 3, "cubic": np.polyval(P, 1) - np.polyval(P, 0)}


def prefix_curve(s, lengths_ns, windows=None):
    """dG_bind from the first t ns of every tape, for each t: per replicate (R, n) and pooled (n,)."""
    windows = s.dense if windows is None else windows
    per, pooled = [], []
    for t in lengths_ns:
        n = int(round(t / s.dt_ns))
        reads = lambda R: {k: np.full((len(s.lams[k]), R), n, dtype=int) for k in s.keys}
        per.append([s.estimate(windows, reads(1), [r]) for r in range(s.R)])
        pooled.append(s.estimate(windows, reads(s.R), list(range(s.R))))
    return np.array(per).T, np.array(pooled)


def discard_curve(s, starts_ns, windows=None):
    """dG_bind using samples from t to the end of every tape, for each t: per replicate and pooled."""
    windows = s.dense if windows is None else windows
    per, pooled = [], []
    for t in starts_ns:
        sl = s.sliced(start_ns=t)
        per.append([sl.estimate(windows, sl.full_reads([r]), [r]) for r in range(s.R)])
        pooled.append(sl.estimate(windows, sl.full_reads(range(s.R)), list(range(s.R))))
    return np.array(per).T, np.array(pooled)


def slice_curve(s, starts_ns, width_ns=0.5, windows=None):
    """dG_bind from the slice [t, t + width) of every tape, for each t: per replicate and pooled.
    Every slice has the same number of samples, so a slice that disagrees with the others is
    evidence of genuine relaxation over time, not of small-sample estimator bias."""
    windows = s.dense if windows is None else windows
    per, pooled = [], []
    for t in starts_ns:
        sl = s.sliced(start_ns=t, stop_ns=t + width_ns)
        per.append([sl.estimate(windows, sl.full_reads([r]), [r]) for r in range(s.R)])
        pooled.append(sl.estimate(windows, sl.full_reads(range(s.R)), list(range(s.R))))
    return np.array(per).T, np.array(pooled)


def equilibration_times(s, key):
    """pymbar.detect_equilibration on every tape of a stage: (K, R) array of t0 in ns. t0 is the
    start time that maximises the number of effectively independent samples after it."""
    K = len(s.lams[key])
    return np.array([[timeseries.detect_equilibration(s.grad[key][k, r], fast=True, nskip=10)[0] * s.dt_ns
                      for r in range(s.R)] for k in range(K)])


def poison_unread(s, env, seed=0):
    """A copy of system `s` in which every sample `env` did not read is replaced by garbage.
    Re-running a policy on it must give identical decisions if the policy never looks ahead."""
    from .estimators import System
    d = {k: getattr(s, k) for k in ("name", "path", "manifest", "keys", "R", "lams", "a3fe_lams", "dt_ns", "corr")}
    rng = np.random.default_rng(seed)
    d["grad"] = {k: v.copy() for k, v in s.grad.items()}
    d["ukl"] = {k: v.copy() for k, v in s.ukl.items()}
    for key in s.keys:
        for w in range(len(s.lams[key])):
            for ri, r in enumerate(env.reps):
                n = env.read_n[key][w, ri]
                d["grad"][key][w, r, n:] = rng.normal(0, 1e6, s.T[key] - n)
                d["ukl"][key][w, r, n:] = 1e6
    return System(d, s.ti_stages, s.burn_ns)
