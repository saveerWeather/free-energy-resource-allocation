"""Call the original authors' code directly, instead of re-implementations, where it can run on
recorded data.

Koby et al. 2025: `check_convergence` from their repository's convergence_test.py
    (github.com/MGKurnikovaGroup/otf_general_public), used unchanged.
a3fe (Clark et al. 2024): `check_equil_multiwindow_paired_t` from a3fe/analyse/detect_equil.py,
    used unchanged, with a3fe's own TI time series (`get_time_series_multiwindow`, from
    a3fe/analyse/process_grads.py) standing in for its MBAR one. The MBAR version shells out to
    SOMD/Slurm tooling; a3fe ships both. Plotting is stubbed out, and a3fe's LamWindow objects are
    replaced by thin stand-ins that serve the recorded data a policy has read.

Source locations: env vars KOBY_SRC (repo root) and A3FE_SRC (package dir containing analyse/).
If a source is missing, `available()` is False and callers fall back to the re-implementation.
"""
import ast
import contextlib
import importlib.util
import io
import os
import sys
import tempfile
import types
from pathlib import Path

import numpy as np

KOBY_SRC = Path(os.environ.get("KOBY_SRC", "external/otf_general_public"))
A3FE_SRC = Path(os.environ.get("A3FE_SRC", "external/a3fe/a3fe"))
_cache = {}


# ---------------------------------------------------------------- Koby et al.
def koby_check_convergence():
    """Their check_convergence(sample, cutoff, n_bins=7) -> (converged, js_distance); prints muted."""
    if "koby" not in _cache:
        f = KOBY_SRC / "convergence_test.py"
        if not f.exists():
            _cache["koby"] = None
        else:
            spec = importlib.util.spec_from_file_location("koby_convergence_test", f)
            mod = importlib.util.module_from_spec(spec)
            with contextlib.redirect_stdout(io.StringIO()):
                spec.loader.exec_module(mod)
            fn = mod.check_convergence

            def quiet(sample, cutoff, n_bins=7):
                with contextlib.redirect_stdout(io.StringIO()):
                    return fn(np.asarray(sample, float), cutoff, n_bins)
            _cache["koby"] = quiet
    return _cache["koby"]


# ---------------------------------------------------------------- a3fe
def _a3fe_module():
    if "a3fe" in _cache:
        return _cache["a3fe"]
    de, pg = A3FE_SRC / "analyse" / "detect_equil.py", A3FE_SRC / "analyse" / "process_grads.py"
    if not (de.exists() and pg.exists()):
        _cache["a3fe"] = None
        return None
    pkg = "a3fe_upstream"
    for name in (pkg, f"{pkg}.analyse"):
        m = types.ModuleType(name); m.__path__ = []; sys.modules[name] = m
    plot = types.ModuleType(f"{pkg}.analyse.plot")
    for fn in ("general_plot", "p_plot", "plot_gelman_rubin_rhat"):
        setattr(plot, fn, lambda *a, **k: None)
    sys.modules[plot.__name__] = plot
    # a3fe's own get_time_series_multiwindow, lifted verbatim from process_grads.py
    src = pg.read_text()
    node = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == "get_time_series_multiwindow")
    from typing import List as _List, Optional as _Optional, Tuple as _Tuple
    ns = {"_np": np, "_List": _List, "_Optional": _Optional, "_Tuple": _Tuple}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(pg), "exec"), ns)
    procg = types.ModuleType(f"{pkg}.analyse.process_grads")
    procg.get_time_series_multiwindow = ns["get_time_series_multiwindow"]

    def ti_series(lambda_windows, output_dir, equilibrated=False, run_nos=None, start_frac=0.0, end_frac=1.0):
        return ns["get_time_series_multiwindow"](lambda_windows, equilibrated=equilibrated, run_nos=run_nos,
                                                 start_frac=start_frac, end_frac=end_frac)
    procg.get_time_series_multiwindow_mbar = ti_series      # the one substitution (see module doc)
    sys.modules[procg.__name__] = procg
    spec = importlib.util.spec_from_file_location(f"{pkg}.analyse.detect_equil", de)
    mod = importlib.util.module_from_spec(spec); sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    _cache["a3fe"] = mod
    return mod


class _Sim:
    def __init__(self, x, dt):
        self.x, self.dt = x, dt

    def read_gradients(self):
        x = self.x
        if len(x) < 400:   # a3fe block-averages into 100 blocks after discarding up to half the run;
            x = np.repeat(x, int(np.ceil(400 / max(len(x), 1))))   # its SOMD output samples more often
                           # than our 4 ps, so short reads are repeated (block means barely change)
        return np.linspace(self.dt, len(self.x) * self.dt, len(x)), list(x)


class _LamWin:
    """Stand-in for a3fe's LamWindow: only what check_equil_multiwindow_paired_t touches."""

    def __init__(self, sims, weight, ns_run1):
        self.sims, self.lam_val_weight, self._ns1 = sims, weight, ns_run1
        self._equilibrated, self._equil_time = False, None

    def _get_valid_run_nos(self, run_nos=None):
        return list(range(1, len(self.sims) + 1)) if run_nos is None else run_nos

    def get_tot_simtime(self, run_nos=None):
        return self._ns1


def a3fe_paired_t(system, env, key, windows, weights):
    """a3fe's check_equil_multiwindow_paired_t on one stage, on what `env` has read.
    Returns (equilibrated, fractional equilibration time)."""
    mod = _a3fe_module()
    wins = []
    for k, w in zip(windows, weights):
        sims = [_Sim(np.asarray(system.grad[key][k, r, :env.read_n[key][k, ri]], float), system.dt_ns)
                for ri, r in enumerate(env.reps)]
        wins.append(_LamWin(sims, float(w), env.read_n[key][k, 0] * system.dt_ns))
    with tempfile.TemporaryDirectory() as d, contextlib.redirect_stdout(io.StringIO()):
        return mod.check_equil_multiwindow_paired_t(wins, output_dir=d)


def available():
    return koby_check_convergence() is not None and _a3fe_module() is not None
