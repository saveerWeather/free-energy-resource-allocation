"""Turning recorded samples into a binding free energy.

Each stage (restrain, discharge, vanish) of each leg (bound, free) contributes a free-energy
difference between its first and last window. Two standard estimators:

  TI    integrate the window means of dH/dlambda over lambda (trapezoid rule). Simple and robust,
        but it draws straight lines between windows, so it is biased wherever the curve bends
        sharply between neighbours.
  MBAR  reweight every sample to every window using the stored cross-energies. No interpolation
        in lambda, but it needs neighbouring windows to sample overlapping configurations.

The hybrid used throughout this project: TI for the discharge stages, MBAR for everything else.
MDM2's discharge windows (charged ligand, 5 windows) have neighbour overlap 0.001-0.005, far below
the ~0.03 rule of thumb, which makes MBAR unstable there; dH/dlambda for discharge is smooth, so
TI's discretisation error is small (and cancels between legs). See notebooks/walkthrough.ipynb.

Legs combine exactly as in a3fe (Leg.dg_multiplier = -1 for the bound leg; the analytical
restraint correction is added to the bound leg):

    dG_bind = dG_free - (dG_bound + dG_restraint_correction)
"""
import contextlib
import io
import logging
import warnings

import numpy as np

with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
    import pymbar
logging.getLogger("pymbar").setLevel(logging.ERROR)
warnings.filterwarnings("ignore", module="pymbar")

from .data import KT

STRIDE = 4   # MBAR keeps every 4th sample (16 ps); dH/dlambda decorrelates in ~4-15 ps


def trapezoid_weights(x):
    """Weights w with  sum_k w_k f(x_k)  = trapezoid integral of f over the points x."""
    x = np.asarray(x, float)
    w = np.zeros_like(x)
    w[:-1] += np.diff(x) / 2
    w[1:] += np.diff(x) / 2
    return w


def mbar(u_blocks):
    """MBAR free-energy difference (kcal/mol) between the first and last state.

    u_blocks[i] is an (N_i, K) array: energies (kcal/mol) of the N_i samples drawn at state i,
    evaluated at all K states. Returns (dG, pymbar.MBAR object)."""
    N = np.array([len(b) for b in u_blocks])
    u_kn = np.vstack(u_blocks).T / KT
    mb = pymbar.MBAR(u_kn, N, initialize="BAR")      # BAR initial guess: ~10x faster, same answer
    return mb.compute_free_energy_differences(compute_uncertainty=False)["Delta_f"][0, -1] * KT, mb


class System:
    """One recorded system plus the estimators that turn (partial) reads of its tapes into dG_bind.

    A "read" is described per stage by `read_n`, a (K, R') int array: how many samples of each
    window's tape have been read, for each of the R' replicates in use (`reps`).

    burn_ns: burn-in discarded by the estimator. Time read is still paid for, but the first
    burn_ns of each tape is left out of the estimate (or the first half of what was read, if
    less than 2 * burn_ns has been read, so a short read is never discarded entirely)."""

    TI_STAGES = ("discharge",)

    def __init__(self, d, ti_stages=None, burn_ns=0.0):
        self.__dict__.update(d)
        self.ti_stages = self.TI_STAGES if ti_stages is None else tuple(ti_stages)
        self.burn_ns = float(burn_ns)
        self.burn_n = int(round(self.burn_ns / self.dt_ns))
        self.sign = {k: (+1 if k[0] == "free" else -1) for k in self.keys}
        self.T = {k: self.grad[k].shape[2] for k in self.keys}
        self.dense = {k: np.arange(len(self.lams[k])) for k in self.keys}
        self.a3fe = {k: np.where(np.isin(self.lams[k], self.a3fe_lams[k]))[0] for k in self.keys}

    # ------------------------------------------------------------------ per stage
    def burn_start(self, read_n):
        """First sample used, per tape: the burn-in, capped at half of what has been read."""
        return np.minimum(self.burn_n, np.asarray(read_n) // 2)

    def stage_dg(self, key, windows, read_n, reps):
        """Stage free energy with this stage's estimator (TI for discharge, MBAR otherwise)."""
        start = self.burn_start(read_n)
        if key[1] in self.ti_stages:
            return self.ti_key(key, windows, read_n, reps, start)
        return self.mbar_key(key, windows, read_n, reps, start=start)

    def ti_key(self, key, windows, read_n, reps, start=None):
        """Trapezoid TI over `windows`; each window's mean pools every sample used (all replicates)."""
        windows = np.asarray(windows)
        start = np.zeros_like(read_n) if start is None else start
        g = [sum(self.grad[key][k, r, start[k, i]:read_n[k, i]].sum() for i, r in enumerate(reps))
             / max(1, (read_n[k] - start[k]).sum()) for k in windows]
        return float(trapezoid_weights(self.lams[key][windows]) @ np.array(g))

    def mbar_key(self, key, windows, read_n, reps, stride=STRIDE, start=None):
        """MBAR over `windows` of one stage, using the samples read so far (after any burn-in)."""
        windows = np.asarray(windows)
        start = np.zeros_like(read_n) if start is None else start
        blocks = []
        for k in windows:
            rows = [self.ukl[key][k, r, start[k, i]:read_n[k, i]:stride][:, windows] for i, r in enumerate(reps)
                    if read_n[k, i] > start[k, i]]
            blocks.append(np.vstack(rows).astype(float) if rows else np.zeros((0, len(windows))))
        return mbar(blocks)[0]

    def overlap(self, key, windows=None, reps=None, stride=STRIDE):
        """MBAR overlap matrix of a stage from every recorded sample (rows sum to 1)."""
        windows = self.dense[key] if windows is None else np.asarray(windows)
        reps = range(self.R) if reps is None else reps
        blocks = [np.vstack([self.ukl[key][k, r, ::stride][:, windows] for r in reps]).astype(float) for k in windows]
        return mbar(blocks)[1].compute_overlap()["matrix"]

    # ------------------------------------------------------------------ whole cycle
    def combine(self, per_key):
        """dG_bind from per-stage values: free stages count +1, bound stages -1, minus the correction."""
        return sum(self.sign[k] * v for k, v in per_key.items()) - self.corr

    def full_reads(self, reps):
        return {k: np.full((len(self.lams[k]), len(reps)), self.T[k], dtype=int) for k in self.keys}

    def estimate(self, windows, read_n, reps):
        return self.combine({k: self.stage_dg(k, windows[k], read_n[k], reps) for k in self.keys})

    def reference(self, windows=None):
        """dG_bind from every tape in full, its SEM from the spread of single-replicate estimates,
        and those single-replicate estimates."""
        windows = self.dense if windows is None else windows
        reps = list(range(self.R))
        dg = self.estimate(windows, self.full_reads(reps), reps)
        per = [self.estimate(windows, self.full_reads([r]), [r]) for r in reps]
        return dg, np.std(per, ddof=1) / np.sqrt(len(per)), np.array(per)

    def equilibration_starts(self, nskip=5):
        """Per tape, the first equilibrated sample: pymbar's automated equilibration detection
        (Chodera 2016) on that tape's full dU/dlambda series. {key: (K, R) int array}."""
        from pymbar import timeseries
        return {k: np.array([[timeseries.detect_equilibration(self.grad[k][w, r], nskip=nskip)[0]
                              for r in range(self.R)] for w in range(self.grad[k].shape[0])])
                for k in self.keys}

    def reference_equilibrated(self, windows=None, starts=None):
        """Like reference(), but each tape's detected unequilibrated start is discarded first
        (capped at half the tape). This is the answer policies are scored against."""
        windows = self.dense if windows is None else windows
        starts = self.equilibration_starts() if starts is None else starts

        def est(reps):
            per_key = {}
            for k in self.keys:
                read_n = np.full((len(self.lams[k]), len(reps)), self.T[k], dtype=int)
                start = np.minimum(starts[k][:, reps], read_n // 2)
                if k[1] in self.ti_stages:
                    per_key[k] = self.ti_key(k, windows[k], read_n, reps, start)
                else:
                    per_key[k] = self.mbar_key(k, windows[k], read_n, reps, start=start)
            return self.combine(per_key)

        reps = list(range(self.R))
        dg = est(reps)
        per = [est([r]) for r in reps]
        return dg, np.std(per, ddof=1) / np.sqrt(len(per)), np.array(per)

    def sliced(self, start_ns=0.0, stop_ns=None):
        """A copy of the system whose tapes keep only samples in [start_ns, stop_ns): used to test
        what discarding the start of every tape (burn-in) does to the answer."""
        a = int(round(start_ns / self.dt_ns))
        b = None if stop_ns is None else int(round(stop_ns / self.dt_ns))
        d = {k: getattr(self, k) for k in ("name", "path", "manifest", "keys", "R", "lams", "a3fe_lams", "dt_ns", "corr")}
        d["grad"] = {k: v[:, :, a:b] for k, v in self.grad.items()}
        d["ukl"] = {k: v[:, :, a:b] for k, v in self.ukl.items()}
        return System(d, self.ti_stages, self.burn_ns)
