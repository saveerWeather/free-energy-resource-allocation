"""On-the-fly (OTF) per-window stopping, after Koby, Gutkin, Patel & Kurnikova,
J. Chem. Inf. Model. 65, 4932 (2025), re-implemented from their code
(github.com/MGKurnikovaGroup/otf_general_public: convergence_test.py, otf_*/..._simulate.py,
otf_rbfe/analysis/analysis_gt.py).

Structurally different from every other policy here. The others ask "which window is noisiest?"
and move time between windows. OTF asks, for each simulation separately, "has this one
equilibrated and converged yet?", and stops it when it has. It also throws away each
simulation's detected equilibration period when estimating, which the noise-based policies
never do.

Per tape (one window, one replicate), exactly as in their code:
  1. Run `t_init` ns.
  2. Equilibration: pymbar `detect_equilibration` on the dU/dλ series; drop everything before t0.
  3. Decorrelate the rest: pymbar `subsample_correlated_data(..., conservative=True)`.
  4. Converged if the Jensen-Shannon distance (scipy, natural log; i.e. sqrt of the divergence)
     between histograms of the first and second half of that decorrelated series is <= `cutoff`
     AND there are more than 50 decorrelated samples. Histograms: 8 bins whose 7 interior edges
     sit at min + i/8 * range of the whole decorrelated series (shared by both halves).
  5. Otherwise run `t_add` more ns and repeat.
Their caps (6.5 / 10.5 ns per window) are longer than our 5 ns tapes, so the tape end is the cap.

Estimate: same estimators as every other policy (TI for discharge, MBAR elsewhere), but each tape
contributes only samples after its detected equilibration time (their analysis does this too).

Like a3fe's rule, OTF has no budget: total spend is an outcome. To trace error vs budget we sweep
the convergence cutoff (looser cutoff = earlier stopping = less spent), for a given
(t_init, t_add) protocol. Their paper's cutoff, 0.1, is one of the swept values, so the curve passes
through their exact setting. Protocol B (1.5 / 0.5 ns) is the one the paper recommends for absolute
binding free energies like ours (protocol C was "significantly less accurate" there), so B is the
one used for conclusions, untuned. C (1.0 / 0.25) and D (0.5 / 0.25), recommended for easy relative
calculations, are kept for comparison.
"""
import warnings

import numpy as np
from scipy.spatial.distance import jensenshannon

from ..estimators import trapezoid_weights
from ..replay import Replay

with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    from pymbar import timeseries

CUTOFFS = np.unique(np.append(np.geomspace(0.6, 0.04, 12), 0.1))[::-1]   # big cutoff = stop early; 0.1 = paper
PAPER_CUTOFF = 0.1
MIN_SAMPLES = 50


def _equilibrated(system, key, k, rep, n):
    """Detected equilibration index and the decorrelated post-equilibration dU/dλ of the first
    n samples of one tape (cached: the answer depends only on what has been read)."""
    cache = system.__dict__.setdefault("_otf_aed", {})     # lives on the system, so copies never share it
    ck = (key, k, rep, n)
    if ck not in cache:
        x = np.asarray(system.grad[key][k, rep, :n], float)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            t0 = int(timeseries.detect_equilibration(x)[0]) if n > 2 else 0
            eq = x[t0:]
            idx = timeseries.subsample_correlated_data(eq, conservative=True) if len(eq) > 2 else np.arange(len(eq))
        cache[ck] = (t0, eq[np.asarray(idx, int)])
    return cache[ck]


def js_converged(sample, cutoff, n_bins=7):
    """Their `check_convergence`: JS distance between the two chronological halves."""
    sample = np.asarray(sample, float)
    if len(sample) < 2:
        return False, 1.0
    lo, rng = sample.min(), sample.max() - sample.min()
    edges = lo + (np.arange(n_bins) + 1) / (n_bins + 1) * rng
    h = len(sample) // 2

    def frac(d):
        return np.bincount(np.searchsorted(edges, d, side="right"), minlength=n_bins + 1) / len(d)

    d = float(jensenshannon(frac(sample[:h]), frac(sample[h:])))
    return d <= cutoff, d


def _check(sample, cutoff):
    """Koby et al.'s own check_convergence when their code is available (identical to js_converged
    on 2000 random series; see _upstream.py), else the re-implementation."""
    from . import _upstream
    f = _upstream.koby_check_convergence()
    return f(sample, cutoff) if f is not None else js_converged(sample, cutoff)


def estimate_per_run_ti(env, windows, start):
    """Their analysis (analysis_gt.py): per run, the mean dU/dλ of each window after its detected
    equilibration, integrated over λ (they use Gaussian quadrature on their schedule; trapezoid on
    our recorded grid), then the runs' dG values averaged.

    NOT used for scoring: on our grid, trapezoid TI differs from the scoring estimator by 2.6
    kcal/mol on MDM2 even with all data (-18.60 vs -21.19), a pure quadrature offset that would
    penalise OTF for the estimator, not its decisions. Their quadrature needs their λ schedule,
    which the recordings don't have. So OTF keeps their stopping test (called directly) and their
    discarding of each run's detected equilibration, and integrates with the common estimator."""
    s = env.s
    dgs = []
    for ri, r in enumerate(env.reps):
        per = {}
        for key in s.keys:
            idx = np.asarray(windows[key])
            g = [s.grad[key][k, r, min(start[key][k, ri], env.read_n[key][k, ri] - 1):env.read_n[key][k, ri]].mean() for k in idx]
            per[key] = float(trapezoid_weights(s.lams[key][idx]) @ np.array(g))
        dgs.append(s.combine(per))
    return float(np.mean(dgs))


def run_one(system, reps, windows, cutoff, t_init=1.0, t_add=0.25, estimator="common"):
    """One OTF run. Returns (ns spent, dG estimate, env, start) where start holds each tape's
    detected equilibration index."""
    env = Replay(system, reps)
    start = {key: np.zeros_like(env.read_n[key]) for key in system.keys}
    for key in system.keys:
        for k in windows[key]:
            for ri, rep in enumerate(env.reps):
                env.read(key, k, ri, t_init)
                while True:
                    n = int(env.read_n[key][k, ri])
                    t0, samp = _equilibrated(system, key, k, rep, n)
                    ok, _ = _check(samp, cutoff)
                    if (ok and len(samp) > MIN_SAMPLES) or n >= system.T[key]:
                        break
                    env.read(key, k, ri, t_add)
                start[key][k, ri] = t0
    est = estimate_per_run_ti(env, windows, start) if estimator == "theirs" else estimate(env, windows, start)
    return env.spent_ns, est, env, start


def estimate(env, windows, start):
    """dG_bind using, for each tape, only the samples after its detected equilibration."""
    s, per = env.s, {}
    for key in s.keys:
        w = np.asarray(windows[key])
        st = np.minimum(start[key], env.read_n[key] - 1)
        if key[1] in s.ti_stages:
            per[key] = s.ti_key(key, w, env.read_n[key], env.reps, st)
        else:
            per[key] = s.mbar_key(key, w, env.read_n[key], env.reps, start=st)
    return s.combine(per)


def run(system, windows, reps, checkpoints, t_init=1.0, t_add=0.25, cutoffs=CUTOFFS):
    """Sweep the cutoff; returns (spend, estimate) points sorted by spend (checkpoints unused)."""
    rows = [run_one(system, reps, windows, c, t_init, t_add)[:2] for c in cutoffs]
    return np.array(sorted(rows), float), None
