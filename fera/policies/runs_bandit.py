"""Run-aware bandits: each step either EXTENDS an open run of a window or OPENS a new run of it.

The other bandits (thompson.py, ucb.py) always read every replicate of a window together, so the
number of runs per window is fixed. Here it is a decision. One window's error is modelled as

    var_k(n, T) = w_k^2 * [ sb2_k / n  +  sw2_k / T ]          (independent between windows)
    bias        = sum_k  sign_k * w_k * n_k * A_k / T_k          (equilibration: the SAME direction in
    error       = sum_k var_k  +  bias^2                          most windows, so it adds up
                                                                  across windows before squaring)

    w_k    trapezoid weight of the window (its share of the integral)
    n, T   runs open, total ns read over them
    sb2_k  between-run variance: each run sits in its own region of phase space; only more RUNS
           average it away.                                  (a3fe's replicate-disagreement idea)
    sw2_k  within-run variance per ns (variance x statistical inefficiency x dt): shrinks with
           total TIME however it is split.
    A_k    equilibration lump per run (value x ns): the run's early, not-yet-equilibrated part.
           Every new run brings another lump; extending only dilutes the ones already there.
           (Koby et al. 2025 detect equilibration per run; see below for why it is pooled here.)

Actions on window k, each reading `step_ns`:
    extend   T -> T + step                    (on the open run with the most tape left)
    open     n -> n + 1, T -> T + step        (only if an unopened replicate exists)
gain = error(now) - error(after); take the best (window, action) over all windows.
sign_k is +1 on the free leg and -1 on the bound leg, as in the free energy cycle.

Parameters are estimated from what has been read:
    g, sw2   pymbar detect_equilibration on each open run -> statistical inefficiency; sw2 is
             var(post-equilibration samples) * g * dt, pooled over the window's runs
    sb2      runs >= 2: var of the runs' post-equilibration means minus what sw2 explains (>= 0);
             runs == 1: borrowed, sb2 = rho_b * sw2, with rho_b = mean sb2 / sw2 over the windows
             that have >= 2 runs (1 / 5 ns before any do)
    A        equilibration bias, estimated for the WHOLE SYSTEM. Per run, lump ~ t * (mean of first half -
             mean of second half) / 2. One run's gap is mostly noise, and per-run equilibration
             detection on 1-2 ns reads misses most of the drift (checked on MDM2), so the lumps are
             summed with the cycle's signs over "scout" windows (every SCOUT_EVERY-th window, whose
             first run the pilot reads to SCOUT_NS so its equilibration is visible) and scaled up to all
             windows: shared drift adds up, noise averages out. The total is split across windows
             in proportion to |w_k| * sqrt(sw2_k).
             Assumes every run equilibrates over a similar timescale.
Thompson draws sb2 and sw2 from scaled-inverse-chi^2 posteriors (dof n-1, or BORROWED_DOF when borrowed,
and N_eff-1) and the system lump from a normal with its noise. UCB inflates sb2 by
(1 + c sqrt(ln N / pulls_k)) and uses the lump's point estimate.

The final estimate is the same pooled estimator every other policy uses (no data discarded).
"""
import warnings

import numpy as np

from ..estimators import trapezoid_weights
from ..replay import Replay, Trace

with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    from pymbar import timeseries

PILOT_NS = 0.2
SCOUT_NS = 1.5     # equilibration (1-2 ns) only shows in runs at least this long
SCOUT_EVERY = 4
BORROWED_DOF = 4  # a borrowed sb2 is a pooled estimate: not as uncertain as one from 2 runs
RHO_B0 = 1 / 5.0


def _run_stats(system, key, k, rep, n):
    """(t0, mean_pre, mean_post, var_post, g, n_eff) for the first n samples of one tape, cached."""
    cache = system.__dict__.setdefault("_runs_bandit", {})
    ck = (key, k, rep, n)
    if ck not in cache:
        x = np.asarray(system.grad[key][k, rep, :n], float)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            t0, g, neff = timeseries.detect_equilibration(x) if n > 10 else (0, 1.0, n)
        t0 = int(t0)
        post = x[t0:]
        pre = x[:t0] if t0 > 0 else post[:1]
        h = max(n // 2, 1)
        cache[ck] = (t0, float(pre.mean()), float(post.mean()), float(post.var(ddof=1)) if len(post) > 1 else 0.0,
                     float(max(g, 1.0)), float(max(neff, 2.0)), float(x[:h].mean() - x[h:].mean()) if n > 1 else 0.0)
    return cache[ck]


class Window:
    __slots__ = ("key", "k", "w", "sw2", "A", "sb2", "n", "T", "neff", "has_sb2", "varA")


def _window(system, env, key, k, w):
    dt = system.dt_ns
    opened = [ri for ri in range(len(env.reps)) if env.read_n[key][k, ri] > 0]
    st = [_run_stats(system, key, k, env.reps[ri], int(env.read_n[key][k, ri])) for ri in opened]
    lens = np.array([env.read_n[key][k, ri] * dt for ri in opened])
    W = Window()
    W.key, W.k, W.w, W.n, W.T = key, k, w, len(opened), float(lens.sum())
    W.neff = float(sum(s[5] for s in st))
    W.sw2 = float(np.average([s[3] * s[4] * dt for s in st], weights=lens))
    # equilibration lump per run from the first-half vs second-half gap: lump ~ t * gap / 2
    W.A = float(np.mean([st_[6] * L / 2 for st_, L in zip(st, lens)]))
    W.varA = float(np.mean(lens) * W.sw2 / W.n)        # noise of that estimate (gap noise ~ 4 sw2 / t)
    if W.n >= 2:
        means = np.array([s[2] for s in st])
        W.sb2 = float(max(0.0, means.var(ddof=1) - np.mean(W.sw2 / lens)))
        W.has_sb2 = True
    else:
        W.sb2, W.has_sb2 = 0.0, False
    return W


def _var(w, sb2, sw2, n, T):
    return w * w * (sb2 / n + sw2 / T)


def run(system, windows, reps, checkpoints, mode="thompson", c=1.0, seed=0, step_ns=0.1, scout_every=SCOUT_EVERY):
    rng = np.random.default_rng(seed)
    env, trace = Replay(system, reps), Trace(checkpoints)
    R = len(env.reps)
    for key in system.keys:                       # pilot: one run per window; every SCOUT_EVERY-th
        for j, k in enumerate(windows[key]):     # window's run is read to SCOUT_NS, long enough to
            env.read(key, k, 0, SCOUT_NS if j % scout_every == 0 else PILOT_NS)   # show equilibration
    scouts = {(key, k) for key in system.keys for j, k in enumerate(windows[key]) if j % scout_every == 0}
    trace.record(env)
    weights = {key: dict(zip(windows[key], trapezoid_weights(system.lams[key][windows[key]]))) for key in system.keys}
    stats = {(key, k): _window(system, env, key, k, weights[key][k]) for key in system.keys for k in windows[key]}
    pulls = {wk: 1 for wk in stats}
    while not trace.done:
        rb = [W.sb2 / W.sw2 for W in stats.values() if W.has_sb2 and W.sw2 > 0]
        rho_b = float(np.mean(rb)) if rb else RHO_B0
        # equilibration bias, estimated for the whole system: sum the (noisy) per-window lumps with the
        # cycle's signs, so shared drift adds up and noise averages out, then split the total
        # across windows in proportion to |weight| x noise
        # (measured on the scout windows, whose runs are long enough to show it, then scaled up)
        scale = {wk: abs(W.w) * np.sqrt(W.sw2) for wk, W in stats.items()}
        tot = sum(scale.values()) or 1.0
        up = tot / (sum(scale[wk] for wk in scouts) or tot)
        S = up * sum(system.sign[wk[0]] * stats[wk].w * stats[wk].A for wk in scouts)
        if mode == "thompson":
            S += rng.normal() * up * np.sqrt(sum(stats[wk].w ** 2 * stats[wk].varA for wk in scouts))
        lump = {wk: S * scale[wk] / tot for wk in stats}            # = sign_k * w_k * A_k
        contrib = {wk: W.n * lump[wk] / W.T for wk, W in stats.items()}
        bias = sum(contrib.values())
        total = sum(pulls.values())
        best = None
        for wk, W in stats.items():
            key, k = wk
            sb2, dof_b = (W.sb2, W.n - 1) if W.has_sb2 else (rho_b * W.sw2, BORROWED_DOF)
            sw2 = W.sw2
            if mode == "thompson":
                sb2 = sb2 * dof_b / max(rng.chisquare(dof_b), 1e-9)
                dof = max(W.neff - 1, 1.0)
                sw2 = W.sw2 * dof / max(rng.chisquare(dof), 1e-9)
            else:
                sb2 *= 1 + c * np.sqrt(np.log(total) / pulls[wk])
            now = _var(W.w, sb2, sw2, W.n, W.T) + bias ** 2
            unit = lump[wk]                                   # bias contribution per (run / ns)
            room = [ri for ri in range(R) if 0 < env.read_n[key][k, ri] < system.T[key]]
            if room:
                b2 = bias - contrib[wk] + unit * W.n / (W.T + step_ns)
                g = now - (_var(W.w, sb2, sw2, W.n, W.T + step_ns) + b2 ** 2)
                if best is None or g > best[0]:
                    best = (g, wk, "extend", max(room, key=lambda ri: system.T[key] - env.read_n[key][k, ri]))
            fresh = [ri for ri in range(R) if env.read_n[key][k, ri] == 0]
            if fresh:
                b2 = bias - contrib[wk] + unit * (W.n + 1) / (W.T + step_ns)
                g = now - (_var(W.w, sb2, sw2, W.n + 1, W.T + step_ns) + b2 ** 2)
                if best is None or g > best[0]:
                    best = (g, wk, "open", fresh[0])
        if best is None:
            break
        _, (key, k), _, ri = best
        env.read(key, k, ri, step_ns)
        pulls[(key, k)] += 1
        stats[(key, k)] = _window(system, env, key, k, weights[key][k])
        trace.record(env)
    return trace.array(), env


def run_thompson(system, windows, reps, checkpoints, seed=0, step_ns=0.1):
    return run(system, windows, reps, checkpoints, mode="thompson", seed=seed, step_ns=step_ns)


def run_ucb(system, windows, reps, checkpoints, c=1.0, step_ns=0.1, scout_every=SCOUT_EVERY):
    return run(system, windows, reps, checkpoints, mode="ucb", c=c, step_ns=step_ns, scout_every=scout_every)
