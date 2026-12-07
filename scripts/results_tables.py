"""Like-for-like results: a3fe and Koby at their REAL run budgets, the bandit stopped at the same budgets.

    python scripts/results_tables.py      # from the repo root (~2 min; needs data/)

a3fe and Koby take no budget: each saved row is a separate complete run (a3fe at one C, Koby at one
cutoff) ending wherever it ends. So we take those rows as they are (4-replicate subset, 60-420 ns),
and re-run the bandit (Runs-UCB c=1, a3fe grid, all 4 replicates) with exactly those budgets as its
checkpoints. Error = |estimate - answer|, answer = results/<sys>/reference_equilibrated.json a3fe dg.
Writes results_matched.npz: <sys>_<method>_ns, <sys>_<method>_err for a3fe / koby / bandit.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fera import System, load                          # noqa: E402
from fera.evaluation import load_results               # noqa: E402
from fera.policies import registry                     # noqa: E402

LO, HI = 60.0, 420.0
SYSTEMS = {"mdm2": "mdm2_pip2_5ns", "t4l": "t4l_benzene"}
LABELS = {"a3fe": "a3fe rule (a3fe)", "koby": "OTF t_init=1.5 t_add=0.5 (a3fe)"}
specs = {sp.label: sp for sp in registry()}
out = {}
for short, name in SYSTEMS.items():
    r = load_results(name)
    full = [s for s in r["subsets"] if len(s) == 4][0]
    ref = json.loads((ROOT / "results" / name / "reference_equilibrated.json").read_text())["a3fe"]["dg"]
    budgets = []
    for m, lab in LABELS.items():
        rows = np.asarray(r["runs"][lab][full][0], float)
        _, idx = np.unique(rows[:, 0], return_index=True)
        rows = rows[idx]
        rows = rows[(rows[:, 0] >= LO) & (rows[:, 0] <= HI)]
        out[f"{short}_{m}_ns"], out[f"{short}_{m}_err"] = rows[:, 0], np.abs(rows[:, 1] - ref)
        budgets += list(rows[:, 0])
    budgets = np.array(sorted(set(budgets)))
    rows = np.asarray(specs["Runs-UCB c=1 (a3fe)"].run(System(load(ROOT / "data" / name)), list(full), budgets, seed=0))
    out[f"{short}_bandit_ns"], out[f"{short}_bandit_err"] = rows[:, 0], np.abs(rows[:, 1] - ref)
    print(f"{short}: answer {ref:.3f}")
    for m in ("a3fe", "koby", "bandit"):
        print(f"  {m:7s}", " ".join(f"{n:.0f}:{e:.2f}" for n, e in zip(out[f'{short}_{m}_ns'], out[f'{short}_{m}_err'])))
np.savez(ROOT / "results" / "results_matched.npz", **out)
