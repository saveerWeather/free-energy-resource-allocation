"""Re-run the bandit (Runs-UCB c=1, a3fe grid, all 4 replicates) and record its allocation over time.

    python scripts/bandit_allocation.py      # from the repo root (needs data/)

Writes alloc_<system>.npz with, for budgets B (ns spent, both legs together):
    ns[b, col, rep]   ns read of that (window, replicate) tape when the spend first reached B[b]
    cols are every (leg, stage, window) of the a3fe grid in cycle order; leg/stage/lam label them
Also results.npz: the error curves the results scene draws (recomputed from results/*.pkl).
Does not modify fera: it swaps runs_bandit's Replay for a subclass that snapshots read_n.
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fera import System, load                          # noqa: E402
from fera.policies import runs_bandit                  # noqa: E402
from fera.replay import Replay                         # noqa: E402

OUT = ROOT / "results" / "allocation"
OUT.mkdir(parents=True, exist_ok=True)
BUDGETS = np.arange(2.0, 200.01, 2.0)                    # snapshot grid (ns)
CHECKS = np.array([100.0, 136.4, 186.6, 255.7, 350.6])     # same as run_policies (rounded); stop after 351


class Recording(Replay):
    snaps = None

    def read(self, key, k, ri, ns):
        out = super().read(key, k, ri, ns)
        spent = self.spent_ns
        while self.snaps["i"] < len(BUDGETS) and spent >= BUDGETS[self.snaps["i"]] - 1e-9:
            self.snaps["rows"].append({kk: v.copy() for kk, v in self.read_n.items()})
            self.snaps["spent"].append(spent)
            self.snaps["i"] += 1
        return out


def main():
    cps_all = np.geomspace(15.0, 1700.0, 16)
    cps = cps_all[cps_all <= 360]
    runs_bandit.Replay = Recording
    for name in ["mdm2_pip2_5ns", "t4l_benzene", "toluene_free"]:
        s = System(load(ROOT / "data" / name))
        Recording.snaps = {"i": 0, "rows": [], "spent": []}
        snaps = Recording.snaps
        win = s.a3fe
        rows, env = runs_bandit.run_ucb(s, win, list(range(s.R)), cps, c=1.0)
        cols, legs, stages, lams = [], [], [], []
        for key in s.keys:
            for k in win[key]:
                cols.append((key, k)); legs.append(key[0]); stages.append(key[1]); lams.append(s.lams[key][k])
        ns = np.array([[[snap[key][k, r] * s.dt_ns for r in range(s.R)] for key, k in cols] for snap in snaps["rows"]])
        final = np.array([[env.read_n[key][k, r] * s.dt_ns for r in range(s.R)] for key, k in cols])
        np.savez(OUT / f"alloc_{name}.npz", budgets=BUDGETS[:len(ns)], spent=np.array(snaps["spent"]), ns=ns,
                 final=final, final_spent=env.spent_ns, legs=np.array(legs), stages=np.array(stages),
                 lams=np.array(lams), tape_ns=np.array([s.T[key] * s.dt_ns for key, _ in cols]))
        # replicates opened per window at the checkpoints
        opened = lambda a: (a > 0).sum(axis=1).mean()
        msg = []
        for B in (100, 136, 187, 256, 351):
            j = np.searchsorted(BUDGETS, B)
            if j < len(ns):
                msg.append(f"{B}:{opened(ns[j]):.2f}")
        print(name, "windows", len(cols), "final spent", round(env.spent_ns, 1), "final reps/window", round(opened(final), 2),
              "| reps/window", " ".join(msg), "| rows", np.round(rows, 2).tolist(), flush=True)
        n_otf = len(cols) * s.R * 1.5
        print("   OTF minimum (1.5 ns x windows x reps) =", n_otf)


if __name__ == "__main__":
    main()
