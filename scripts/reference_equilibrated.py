"""Write the scoring reference that discards each tape's unequilibrated start.

    python scripts/reference_equilibrated.py      # all three systems

For each system: dG_bind on a3fe's grid (and the dense grid) from every recorded tape after
discarding that tape's automatically detected equilibration period (pymbar, Chodera 2016).
Writes results/<system>/reference_equilibrated.json. Policies are scored against this value.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fera import System, load  # noqa: E402

SYSTEMS = ["mdm2_pip2_5ns", "t4l_benzene", "toluene_free"]

for name in SYSTEMS:
    s = System(load(ROOT / "data" / name))
    starts = s.equilibration_starts()
    out = {}
    for grid in ("a3fe", "dense"):
        dg, sem, per = s.reference_equilibrated(getattr(s, grid), starts)
        out[grid] = {"dg": dg, "sem": sem, "per_rep": per.tolist()}
    allst = np.concatenate([v.ravel() for v in starts.values()]) * s.dt_ns
    out["discard_ns"] = {"mean": float(allst.mean()), "median": float(np.median(allst)), "max": float(allst.max())}
    out["all_data_a3fe_dg"] = s.reference(s.a3fe)[0]
    (ROOT / "results" / name / "reference_equilibrated.json").write_text(json.dumps(out, indent=1))
    print(name, {g: round(out[g]["dg"], 3) for g in ("a3fe", "dense")}, "all-data", round(out["all_data_a3fe_dg"], 3),
          "discard", {k: round(v, 2) for k, v in out["discard_ns"].items()})
