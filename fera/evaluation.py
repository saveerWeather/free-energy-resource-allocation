"""Scoring policy runs (results/<system>/policy_runs.pkl from scripts/run_policies.py).

The question each policy answers is "after spending B ns, how far is my dG_bind from the truth?".
The truth is unknown, so it has to be estimated from the same recorded data. There are two ways:

1. In-sample (circular) error: |estimate - reference|, with the reference computed from every tape
   of all 4 replicates read in full. Simple, but the reference contains the very samples the policy
   read. As the budget approaches "read everything", the error goes to 0 by construction, and
   policies are rewarded for agreeing with the noise in this particular recording. Used in the
   first version of this project; kept only to show why it misleads.

2. Held-out error (used for every conclusion): a policy runs on 3 replicates, and is scored against
   the 4th replicate's own full-data estimate Y_d, which it never saw. Since the policy's estimate
   X and Y_d are independent and both target the same infinite-sampling answer mu,

       E[(X - Y_d)^2] = E[(X - mu)^2] + Var(Y_d)

   The held-out squared error is the policy's true mean squared error plus a constant that is the
   same for every policy. Rankings and differences between policies are therefore unbiased.
   The price is noise: Var(Y_d) is large (one replicate), and there are only 4 folds.

Both "truths" are available: Y_d on the dense grid or on a3fe's grid (they differ by ~1 kcal/mol
on MDM2). Conclusions are reported under both.
"""
import pickle
import warnings
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
WINDOW = (99.0, 700.0)    # budgets (ns) averaged over: after every pilot, before tapes run out
warnings.filterwarnings("ignore", "Mean of empty slice", RuntimeWarning)


def load_results(name, root=ROOT, burn_ns=0.0):
    """Saved policy runs. With burn_ns > 0, the runs whose estimator discarded burn-in; they are
    scored against the same held-out references as the burn_ns = 0 runs (full tapes), so the two
    are directly comparable fold by fold."""
    fname = "policy_runs.pkl" if burn_ns == 0 else f"policy_runs_burn{burn_ns:g}.pkl"
    with open(Path(root) / "results" / name / fname, "rb") as f:
        res = pickle.load(f)
    if burn_ns != 0:
        with open(Path(root) / "results" / name / "policy_runs.pkl", "rb") as f:
            res["reference_burned"], res["reference"] = res["reference"], pickle.load(f)["reference"]
    return res


def at_checkpoints(rows, cps, rtol=0.01):
    """A run's estimate at each checkpoint budget (log-linear interpolation; nan outside the run).
    Anytime policies record at the checkpoints already, within Trace's 0.5% tolerance (a row at
    657 ns stands for the 660 ns checkpoint), so checkpoints within `rtol` of the first or last
    row are snapped onto it rather than dropped. a3fe's C sweep gives its own budgets."""
    rows = np.asarray(rows, float)
    if len(rows) == 0:
        return np.full(len(cps), np.nan)
    rows = rows[np.argsort(rows[:, 0])]
    lo, hi = rows[0, 0], rows[-1, 0]
    x = np.asarray(cps, float).copy()
    x[(x < lo) & (x >= lo * (1 - rtol))] = lo
    x[(x > hi) & (x <= hi * (1 + rtol))] = hi
    return np.interp(np.log(x), np.log(rows[:, 0]), rows[:, 1], left=np.nan, right=np.nan)


def in_window(cps, window=WINDOW):
    return (cps >= window[0]) & (cps <= window[1])


# ---------------------------------------------------------------- circular (in-sample) error
def circular_errors(res, label, grid="dense"):
    """(subset, checkpoint) |estimate - full-data reference|, for every replicate subset."""
    cps, ref = res["checkpoints"], res["reference"][grid]["dg"]
    return np.array([np.nanmean([np.abs(at_checkpoints(r, cps) - ref) for r in res["runs"][label][sub]], axis=0)
                     for sub in res["subsets"]])


# ---------------------------------------------------------------- held-out error
def held_out_sq_errors(res, label, grid="dense"):
    """(fold, checkpoint) squared error of the run that left replicate d out, against replicate d's
    full-data estimate. Stochastic policies: mean over seeds."""
    cps = res["checkpoints"]
    per = res["reference"][grid]["per_rep"]
    R = len(per)
    out = []
    for d in range(R):
        sub = tuple(r for r in range(R) if r != d)
        out.append(np.nanmean([(at_checkpoints(r, cps) - per[d]) ** 2 for r in res["runs"][label][sub]], axis=0))
    return np.array(out)


def covered(res, label, grid="dense"):
    """Checkpoints at which the policy has an estimate in every fold."""
    return ~np.isnan(held_out_sq_errors(res, label, grid)).any(axis=0)


def common_mask(res, labels, grid="dense", window=WINDOW):
    """Budget-window checkpoints that every one of `labels` reaches. Policies that cannot spend
    little (a3fe's rule, OTF) start their curves later; comparing them on different budgets would
    flatter whichever skips the expensive low-budget region, so comparisons use this mask."""
    m = in_window(res["checkpoints"], window)
    for lab in labels:
        m &= covered(res, lab, grid)
    return m


def held_out_score(res, label, grid="dense", window=WINDOW, mask=None):
    """Per-fold mean squared error over the budget window (and `mask`, if given) -> (folds,)."""
    m = in_window(res["checkpoints"], window) if mask is None else mask & in_window(res["checkpoints"], window)
    se = held_out_sq_errors(res, label, grid)[:, m]
    return np.nanmean(se, axis=1)


def reference_floor(res, grid="dense"):
    """Var(Y_d): the part of the held-out MSE that no policy can remove."""
    return float(np.var(res["reference"][grid]["per_rep"], ddof=1))


def table(res, labels=None, grid="dense", window=WINDOW):
    """One row per policy: mean held-out MSE, its per-fold values, and MSE minus the floor."""
    labels = labels or list(res["runs"])
    floor = reference_floor(res, grid)
    rows = []
    for lab in labels:
        f = held_out_score(res, lab, grid, window)
        rows.append({"label": lab, "family": res["specs"][lab]["family"], "grid": res["specs"][lab]["grid"],
                     "mse": float(np.mean(f)), "excess": float(np.mean(f) - floor), "folds": f})
    return sorted(rows, key=lambda r: r["mse"])


# ---------------------------------------------------------------- tuning and comparisons
def tune(res_dev, grid_ref=("dense", "a3fe")):
    """For each (family, grid) pick the parameter setting with the lowest held-out MSE on the
    development system, averaged over both reference grids. Returns {(family, grid): label}."""
    groups = {}
    for lab, spec in res_dev["specs"].items():
        groups.setdefault((spec["family"], spec["grid"]), []).append(lab)
    best = {}
    for key, labs in groups.items():
        # candidates of one family are compared on the budgets they all reach
        masks = {g: common_mask(res_dev, labs, g) for g in grid_ref}
        score = {lab: np.mean([np.mean(held_out_score(res_dev, lab, g, mask=masks[g])) for g in grid_ref])
                 for lab in labs}
        best[key] = min(labs, key=score.get)
    return best


def paired(res, label, baseline, grid="dense", window=WINDOW):
    """Paired comparison over folds: policy minus baseline held-out MSE (negative = policy better).
    With 4 folds the t-test has 3 degrees of freedom, so only large, consistent differences can
    reach significance; the 95% CI shows how big a difference the data can rule out."""
    a = held_out_score(res, label, grid, window)
    b = held_out_score(res, baseline, grid, window)
    d = a - b
    n = len(d)
    mean, sd = d.mean(), d.std(ddof=1)
    half = stats.t.ppf(0.975, n - 1) * sd / np.sqrt(n)
    if sd == 0:                              # identical runs (e.g. a policy against itself)
        t, p = 0.0, 1.0
    else:
        t = mean / (sd / np.sqrt(n))
        p = 2 * stats.t.sf(abs(t), n - 1)
    return {"label": label, "baseline": baseline, "diff": d, "mean": mean, "ci95": (mean - half, mean + half),
            "t": t, "p": p, "wins": int((d < 0).sum())}


def budget_to_reach(median_err, cps, target):
    """Smallest checkpoint after which the median error stays below `target` (nan if never)."""
    ok = median_err < target
    for i in range(len(cps)):
        rest = np.isfinite(median_err[i:])
        if np.isfinite(median_err[i]) and np.all(ok[i:][rest]):
            return cps[i]
    return np.nan
