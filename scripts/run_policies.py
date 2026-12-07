"""Run every policy configuration on every replicate subset of a recorded system.

    python scripts/run_policies.py                       # both systems
    python scripts/run_policies.py mdm2_pip2_5ns -j 8

Needs the recorded tapes in data/<system>/ (not in git, ~600 MB each). Writes the small result
file results/<system>/policy_runs.pkl, which is all the evaluation and figures need.

Replicate subsets: all 4 replicates, plus the 4 leave-one-out subsets of 3. The leave-one-out
runs are what the held-out evaluation uses (fera/evaluation.py): a policy that never saw
replicate d is scored against replicate d's own full-data estimate.
"""
import argparse
import os
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fera import Replay, System, load                  # noqa: E402
from fera.policies import registry                     # noqa: E402

CHECKPOINTS = np.geomspace(15.0, 1700.0, 16)           # ns of simulation, both legs together
SYSTEMS = ["mdm2_pip2_5ns", "t4l_benzene"]
_CACHE = {}


def get_system(name, burn_ns=0.0):
    if (name, burn_ns) not in _CACHE:
        _CACHE[(name, burn_ns)] = System(load(ROOT / "data" / name), burn_ns=burn_ns)
    return _CACHE[(name, burn_ns)]


def job(name, spec, subset, seed, burn_ns=0.0):
    t = time.time()
    rows = spec.run(get_system(name, burn_ns), list(subset), CHECKPOINTS, seed=seed)
    return spec.label, tuple(subset), rows, time.time() - t


def reference_info(s):
    dg, sem, per = s.reference(s.dense)
    dg3, sem3, per3 = s.reference(s.a3fe)
    # sanity: a policy that reads everything must reproduce the reference exactly
    env = Replay(s, range(s.R))
    for key in s.keys:
        for k in s.dense[key]:
            for ri in range(s.R):
                env.read(key, k, ri, 1e9)
    assert abs(env.estimate() - dg) < 1e-8, (env.estimate(), dg)
    return {"dense": {"dg": dg, "sem": sem, "per_rep": per}, "a3fe": {"dg": dg3, "sem": sem3, "per_rep": per3}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("systems", nargs="*", default=SYSTEMS)
    ap.add_argument("-j", "--jobs", type=int, default=os.cpu_count())
    ap.add_argument("--burn", type=float, default=0.0,
                    help="burn-in (ns) the estimator discards from each tape; results go to policy_runs_burn<b>.pkl")
    ap.add_argument("--only", nargs="+", metavar="FAMILY",
                    help="run only these policy families and merge them into the existing result file")
    args = ap.parse_args()
    for name in args.systems:
        t0 = time.time()
        s = get_system(name, args.burn)
        ref = reference_info(s)
        print(f"{name}: reference dense {ref['dense']['dg']:.3f} ± {ref['dense']['sem']:.3f}, "
              f"a3fe grid {ref['a3fe']['dg']:.3f} ± {ref['a3fe']['sem']:.3f}", flush=True)
        reps = list(range(s.R))
        subsets = [tuple(reps)] + [tuple(r for r in reps if r != d) for d in reps]
        specs = [sp for sp in registry() if not args.only or sp.family in args.only]
        jobs = [(name, spec, sub, 1000 * seed + 10 * i, args.burn) for spec in specs for i, sub in enumerate(subsets)
                for seed in range(spec.seeds)]
        jobs.sort(key=lambda j: j[1].family not in ("GP", "a3fe rule", "OTF"))     # slow ones first
        runs, seconds = {}, {}
        with ProcessPoolExecutor(max_workers=args.jobs) as ex:
            futs = [ex.submit(job, *j) for j in jobs]
            for n, f in enumerate(as_completed(futs), 1):
                label, sub, rows, dt = f.result()
                runs.setdefault(label, {}).setdefault(sub, []).append(rows)
                seconds[label] = seconds.get(label, 0) + dt
                if n % 25 == 0 or n == len(jobs):
                    print(f"  {n}/{len(jobs)} runs  [{time.time() - t0:.0f}s]", flush=True)
        out = {"system": name, "burn_ns": args.burn, "checkpoints": CHECKPOINTS, "subsets": subsets, "reference": ref,
               "specs": {sp.label: asdict(sp) for sp in specs}, "runs": runs, "cpu_seconds": seconds}
        path = ROOT / "results" / name / ("policy_runs.pkl" if args.burn == 0 else f"policy_runs_burn{args.burn:g}.pkl")
        path.parent.mkdir(parents=True, exist_ok=True)
        if args.only:
            with open(path, "rb") as f:
                old = pickle.load(f)
            assert np.allclose(old["checkpoints"], CHECKPOINTS) and old["subsets"] == subsets
            old["specs"].update(out["specs"])
            old["runs"].update(out["runs"])
            old["cpu_seconds"].update(out["cpu_seconds"])
            out = old
        with open(path, "wb") as f:
            pickle.dump(out, f)
        print(f"  wrote {path.relative_to(ROOT)}  [{time.time() - t0:.0f}s]", flush=True)


if __name__ == "__main__":
    main()
