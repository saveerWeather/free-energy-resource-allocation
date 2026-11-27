"""The replay environment: the "world" every allocation policy acts in.

Every (leg, stage, window, replicate) was simulated once, to a fixed length, and saved. Running a
window for t more nanoseconds is equivalent to reading the next t ns of its tape, because SOMD
windows are independent simulations and continuing one just produces the next part of its
trajectory. So a policy never runs MD: it calls `Replay.read`, which advances a per-tape read
pointer and charges the time read to the budget. All policies therefore see identical data, and a
policy can only ever see the prefix of a tape it has paid for (tests/test_replay.py poisons every
unread sample and checks that no policy's decisions change).

Limits of the replay, inherited from what was recorded: a policy cannot extend a tape past its
recorded length (5 ns), cannot add lambda windows outside the recorded grid, and cannot change the
equilibration that preceded production.
"""
import warnings

import numpy as np

from .estimators import trapezoid_weights

PILOT_NS = 0.1   # ns per tape that adaptive policies read up front to get first noise estimates


class Replay:
    """Read pointers for every tape of a System, restricted to the replicates `reps`."""

    def __init__(self, system, reps):
        self.s = system
        self.reps = list(reps)
        self.read_n = {k: np.zeros((len(system.lams[k]), len(self.reps)), dtype=int) for k in system.keys}
        self.capped = 0     # how many reads hit the end of a tape

    def read(self, key, k, ri, ns):
        """Read `ns` more of window k's tape for replicate index ri. Returns the ns actually read."""
        want = int(round(ns / self.s.dt_ns))
        before = self.read_n[key][k, ri]
        after = min(before + want, self.s.T[key])
        self.capped += before + want > self.s.T[key]
        self.read_n[key][k, ri] = after
        return (after - before) * self.s.dt_ns

    def exhausted(self, key, k):
        return bool((self.read_n[key][k] >= self.s.T[key]).all())

    def tape_ns(self, key):
        """Length of one tape of this stage, in ns."""
        return self.s.T[key] * self.s.dt_ns

    @property
    def spent_ns(self):
        return sum(n.sum() for n in self.read_n.values()) * self.s.dt_ns

    def rep_means(self, key):
        """(K, R') mean dH/dlambda of what has been read of each tape (nan where nothing was read)."""
        out = np.full(self.read_n[key].shape, np.nan)
        for k, ri in zip(*np.nonzero(self.read_n[key])):
            out[k, ri] = self.s.grad[key][k, self.reps[ri], :self.read_n[key][k, ri]].mean()
        return out

    def estimate(self):
        """dG_bind from everything read so far (every stage needs >= 2 windows read)."""
        per = {}
        for key in self.s.keys:
            used = np.where(self.read_n[key].sum(axis=1) > 0)[0]
            if len(used) < 2:
                return np.nan
            per[key] = self.s.stage_dg(key, used, self.read_n[key], self.reps)
        return self.s.combine(per)


class Trace:
    """Records (ns spent, dG estimate) the first time spending reaches each checkpoint budget.
    Checkpoints the policy cannot reach (it ran out of tape) are simply never recorded."""

    def __init__(self, checkpoints, rtol=5e-3):
        self.cps, self.next, self.rows, self.rtol = np.asarray(checkpoints, float), 0, [], rtol

    def record(self, env):
        while self.next < len(self.cps) and env.spent_ns >= self.cps[self.next] * (1 - self.rtol):
            self.rows.append((env.spent_ns, env.estimate()))
            self.next += 1

    @property
    def done(self):
        return self.next >= len(self.cps)

    def array(self):
        return np.array(self.rows, float).reshape(-1, 2)


# ---------------------------------------------------------------- helpers shared by policies
def pilot(env, windows, ns=PILOT_NS):
    """Read the first `ns` of every tape of `windows`."""
    for key in env.s.keys:
        for k in windows[key]:
            for ri in range(len(env.reps)):
                env.read(key, k, ri, ns)


def window_stats(env, key, windows):
    """What an adaptive policy can know about each window from what it has read:

        w_k  trapezoid weight of the window on this grid (its share of the integral)
        s_k  noise per sqrt(ns): SD over replicates of the replicate means, times sqrt(ns read per
             replicate). If the window mean has variance s^2/T after T ns, this is s.
        T_k  total ns read (all replicates)
    """
    w = trapezoid_weights(env.s.lams[key][windows])
    m = env.rep_means(key)[windows]
    t = env.read_n[key][windows] * env.s.dt_ns
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        sd = np.nanstd(m, axis=1, ddof=1)
        s_k = sd * np.sqrt(np.nanmean(np.where(t > 0, t, np.nan), axis=1))
    return w, np.nan_to_num(s_k), t.sum(axis=1)


def top_up(env, key, k, target_total_ns):
    """Raise window k's total read time (summed over replicates) to the target, split evenly."""
    have = env.read_n[key][k].sum() * env.s.dt_ns
    if target_total_ns > have:
        for ri in range(len(env.reps)):
            env.read(key, k, ri, (target_total_ns - have) / len(env.reps))


def proportional_targets(score, have, cap, budget):
    """Split `budget` ns across windows in proportion to `score`, respecting what each window has
    already been given (`have`, time cannot be un-spent) and how much tape it has (`cap`):

        target_k = clip(lam * score_k, have_k, cap_k),   lam chosen so that sum(target) = budget

    ("water-filling"). Without the cap, time assigned to an exhausted window would be lost and the
    policy would under-spend its budget."""
    score, have, cap = (np.asarray(a, float) for a in (score, have, cap))
    if budget >= cap.sum():
        return cap.copy()
    if budget <= have.sum():
        return have.copy()
    score = np.maximum(score, 0) + 1e-12 * max(score.max(), 1e-12)   # every window can absorb time
    total = lambda lam: np.clip(lam * score, have, cap).sum()
    lo, hi = 0.0, 1.0
    while total(hi) < budget:
        hi *= 2
    for _ in range(100):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if total(mid) < budget else (lo, mid)
    return np.clip(hi * score, have, cap)
