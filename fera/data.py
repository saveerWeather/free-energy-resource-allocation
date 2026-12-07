"""Load the recorded simulation "tapes" of one system into arrays.

A tape is one (leg, stage, lambda window, replicate) simulation, recorded once to a fixed length
by sims/run.py. SOMD writes a `simfile.dat` per tape with one row per saved sample:

    column 2       dH/dlambda at this window's lambda                         (kcal/mol)
    columns 5..    energy of this sample evaluated at every lambda of the stage (kcal/mol)

The second block is what MBAR needs: it says how likely this configuration would be in every other
window. Columns 0, 1, 3, 4 (step, potential, ...) are not used.

    d = load("data/mdm2_pip2_5ns")
    d["grad"][("bound", "vanish")]   # (K windows, R replicates, T samples)
    d["ukl"][("bound", "vanish")]    # (K, R, T, K): energy of sample t of window k at window l

The first call parses ~360 text files and caches them as data/<name>/tapes.npz (~65 MB).
"""
import json
from pathlib import Path

import numpy as np

KT = 0.0019872041 * 298.15          # kcal/mol at 298.15 K
STAGE_ORDER = ["restrain", "discharge", "vanish"]


def tape_path(root, leg, stage, lam, rep):
    """Path of one recorded tape (rep is 0-based)."""
    return Path(root) / leg / stage / f"lambda_{lam:.4f}" / f"rep_{rep + 1}" / "simfile.dat"


def load(path):
    path = Path(path)
    man = json.loads((path / "manifest.json").read_text())
    keys = [(leg, st) for leg in ("bound", "free") if leg in man["legs"]
            for st in STAGE_ORDER if st in man["legs"][leg]["lambda"]]
    thin = man.get("thin", 1)       # keep every thin-th sample (toluene was saved every 0.8 ps)
    R = man["replicates"]
    cache = path / "tapes.npz"
    if cache.exists():
        z = np.load(cache)
        grad = {k: z[f"g_{k[0]}_{k[1]}"] for k in keys}
        ukl = {k: z[f"u_{k[0]}_{k[1]}"] for k in keys}
    else:
        grad, ukl = {}, {}
        for leg, st in keys:
            grid = man["legs"][leg]["lambda"][st]
            K = len(grid)
            rows = [[np.loadtxt(tape_path(path, leg, st, lam, r), comments="#") for r in range(R)] for lam in grid]
            T = min(len(d) for row in rows for d in row)
            grad[(leg, st)] = np.array([[d[:T:thin, 2] for d in row] for row in rows])
            ukl[(leg, st)] = np.array([[d[:T:thin, 5:5 + K] for d in row] for row in rows]).astype(np.float32)
        np.savez(cache, **{f"g_{k[0]}_{k[1]}": v for k, v in grad.items()},
                 **{f"u_{k[0]}_{k[1]}": v for k, v in ukl.items()})
    first = man["legs"]["bound" if "bound" in man["legs"] else "free"]
    somd = first["somd"]
    return {
        "name": man["name"], "path": path, "manifest": man, "keys": keys, "R": R,
        "lams": {k: np.array(man["legs"][k[0]]["lambda"][k[1]]) for k in keys},
        "a3fe_lams": {k: np.array(man["legs"][k[0]]["a3fe_lambda"][k[1]]) for k in keys},
        "grad": grad, "ukl": ukl,
        "dt_ns": somd["energy_frequency"] * thin * somd["timestep_fs"] * 1e-6,
        # free-leg-only systems (toluene: a solvation free energy) have no restraint correction
        "corr": man["legs"]["bound"]["restraint"]["correction_analytical_kcal"] if "bound" in man["legs"] else 0.0,
    }
