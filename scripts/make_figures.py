"""Regenerate the README figures in figures/ (the notebook draws the rest inline).

    python scripts/make_figures.py            # everything (needs data/ for the data figures)
    python scripts/make_figures.py --results  # only the evaluation figures (needs results/ only)
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fera import System, load                           # noqa: E402
from fera import evaluation as ev                        # noqa: E402
from fera import figures as fg                           # noqa: E402
from fera.policies import FAMILIES, Spec                 # noqa: E402

SYSTEMS = ["mdm2_pip2_5ns", "t4l_benzene"]
DEV = "mdm2_pip2_5ns"
OUT = ROOT / "figures"


def tuned_labels(results):
    """One configuration per (family, grid), chosen on the development system (MDM2)."""
    chosen = ev.tune(results[DEV])
    order = list(FAMILIES)
    return [chosen[k] for k in sorted(chosen, key=lambda k: (order.index(k[0]), k[1] != "a3fe"))]


def evaluation_figures():
    results = {n: ev.load_results(n) for n in SYSTEMS}
    fg.summary(results, tuned_labels(results), path=OUT / "summary_heldout.png")


def data_figures():
    systems = {n: System(load(ROOT / "data" / n)) for n in SYSTEMS}
    fg.thermodynamic_cycle(path=OUT / "thermodynamic_cycle.png")
    fg.burn_in(systems, path=OUT / "burn_in.png")
    s = systems[DEV]
    reps, B = list(range(s.R)), 300.0
    specs = [Spec("uniform", "dense"), Spec("Neyman", "dense"), Spec("SAMTI", "dense"), Spec("GP", "dense"),
             Spec("Thompson", "dense"), Spec("UCB", "dense", (("c", 1.0),))]
    envs, meta = {}, {}
    for sp in specs:
        kw = dict(sp.params)
        if sp.family == "GP":
            kw["start_every"] = 4
        envs[sp.label] = FAMILIES[sp.family](s, s.dense, reps, [B], **kw)[1]
        meta[sp.label] = {"family": sp.family, "grid": sp.grid}
    fg.allocation(s, envs, meta, B, path=OUT / "allocation_mdm2.png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", action="store_true", help="only figures that need results/, not data/")
    args = ap.parse_args()
    evaluation_figures()
    if not args.results:
        data_figures()
    print("figures written to", OUT.relative_to(ROOT))
