"""Allocation policies and the registry of every configuration in the experiment.

Every policy has the same signature

    run(system, windows, reps, checkpoints, **params) -> (rows, env)

windows      {(leg, stage): array of window indices the policy may use}  (system.dense / system.a3fe)
reps         replicate indices the policy may read
checkpoints  budgets (ns) at which to record the estimate
rows         (n, 2) array of (ns spent, dG_bind estimate)

| module      | idea                                                                      |
|-------------|---------------------------------------------------------------------------|
| uniform     | same time for every tape (baseline)                                       |
| neyman      | time proportional to weight x noise (variance-optimal if noise known)     |
| samti       | time proportional to within-window fluctuation                            |
| a3fe_rule   | a3fe's own adaptive loop, swept over its runtime constant C               |
| gp          | Gaussian process over dH/dlambda; greedy reduction of integral variance  |
| thompson    | Thompson sampling over window noise levels                                |
| ucb         | UCB1-style optimism over window noise; optional drift (bias) term         |
| otf         | per-simulation stopping once equilibrated + converged (Koby et al. 2025)  |
| runs_bandit | Thompson / UCB that also choose extend-a-run vs open-a-new-run            |
"""
from dataclasses import dataclass, field

from . import a3fe_rule, gp, neyman, otf, runs_bandit, samti, thompson, ucb, uniform

FAMILIES = {
    "uniform": uniform.run,
    "Neyman": neyman.run,
    "SAMTI": samti.run,
    "a3fe rule": a3fe_rule.run,
    "GP": gp.run,
    "Thompson": thompson.run,
    "UCB": ucb.run,
    "UCB+drift": ucb.run_drift,
    "OTF": otf.run,
    "Runs-Thompson": runs_bandit.run_thompson,
    "Runs-UCB": runs_bandit.run_ucb,
}


@dataclass(frozen=True)
class Spec:
    family: str
    grid: str                       # "dense" or "a3fe"
    params: tuple = field(default=())   # tuning parameters, part of the label
    seeds: int = 1                  # stochastic policies are repeated with this many seeds

    @property
    def label(self):
        p = "".join(f" {k}={v:g}" for k, v in self.params)
        return f"{self.family}{p} ({self.grid})"

    def run(self, system, reps, checkpoints, seed=0):
        windows = system.dense if self.grid == "dense" else system.a3fe
        kw = dict(self.params)
        if self.family == "GP" and self.grid == "dense":
            kw["start_every"] = 4
        if self.family in ("Thompson", "Runs-Thompson"):
            kw["seed"] = seed
        return FAMILIES[self.family](system, windows, reps, checkpoints, **kw)[0]


def registry():
    """Every policy configuration in the experiment (tuning grids included)."""
    specs = [Spec("uniform", "dense"), Spec("uniform", "a3fe"),
             Spec("Neyman", "dense"), Spec("Neyman", "a3fe"),
             Spec("SAMTI", "dense"),
             Spec("a3fe rule", "a3fe"),
             Spec("GP", "dense"), Spec("GP", "a3fe")]
    for grid in ("dense", "a3fe"):
        specs.append(Spec("Thompson", grid, seeds=3))
        specs += [Spec("UCB", grid, (("c", c),)) for c in (0.1, 0.3, 1.0, 3.0, 10.0)]
        specs += [Spec("UCB+drift", grid, (("c", c),)) for c in (0.3, 1.0, 3.0)]
    # Koby et al.'s protocols, on the a3fe grid: B (1.5 / 0.5 ns) is their recommendation for absolute
    # binding free energies (ours); C and D are their shorter ones for easy relative calculations
    # run-aware bandits (number of runs per window is a decision), and even splits with fewer runs
    specs.append(Spec("Runs-Thompson", "a3fe", seeds=3))
    specs += [Spec("Runs-UCB", "a3fe", (("c", c),)) for c in (0.1, 1.0, 10.0)]
    specs += [Spec("uniform", "a3fe", (("runs", r),)) for r in (1, 2)]
    specs += [Spec("OTF", "a3fe", (("t_init", ti), ("t_add", ta))) for ti, ta in ((1.5, 0.5), (1.0, 0.25), (0.5, 0.25))]
    return specs
