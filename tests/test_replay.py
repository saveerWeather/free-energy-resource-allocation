"""Correctness of the replay experiment on the recorded data (skipped if data/ is absent)."""
import numpy as np
import pytest

from fera import Replay
from fera import diagnostics as dx
from fera.policies import Spec, a3fe_rule, otf

BUDGET = [60.0]


def read_everything(s, reps):
    env = Replay(s, reps)
    for key in s.keys:
        for k in s.dense[key]:
            for ri in range(len(reps)):
                env.read(key, k, ri, 1e9)
    return env


def test_reading_everything_reproduces_reference(system):
    env = read_everything(system, range(system.R))
    assert np.isclose(env.estimate(), system.reference()[0], atol=1e-8)
    assert np.isclose(env.spent_ns, sum(len(system.lams[k]) * system.R * system.T[k] for k in system.keys) * system.dt_ns)


def test_reads_are_capped_at_tape_length(system):
    env = Replay(system, [0])
    key = system.keys[0]
    assert np.isclose(env.read(key, 0, 0, 1e6), system.T[key] * system.dt_ns)
    assert env.read(key, 0, 0, 1.0) == 0 and env.exhausted(key, 0)


def test_energy_columns_match_gradients(system):
    for key in system.keys:
        if len(system.lams[key]) > 2:
            fd, g = dx.finite_difference_check(system, key)
            assert np.corrcoef(fd, g)[0, 1] > 0.9


poisoned_copy = dx.poison_unread


SPECS = [Spec("uniform", "dense"), Spec("Neyman", "dense"), Spec("Neyman", "a3fe"), Spec("SAMTI", "dense"),
         Spec("GP", "dense"), Spec("GP", "a3fe"), Spec("Thompson", "a3fe"), Spec("UCB", "dense", (("c", 1.0),)),
         Spec("UCB+drift", "a3fe", (("c", 0.3),))]


@pytest.mark.parametrize("spec", SPECS, ids=lambda s: s.label)
def test_no_lookahead(system, spec):
    """A policy may only use data it has paid for: poisoning every unread sample must leave its
    decisions (what it read) and its estimate unchanged."""
    from fera.policies import FAMILIES
    reps = list(range(system.R))
    windows = system.dense if spec.grid == "dense" else system.a3fe
    kw = dict(spec.params)
    if spec.family == "GP" and spec.grid == "dense":
        kw["start_every"] = 4
    _, env = FAMILIES[spec.family](system, windows, reps, BUDGET, **kw)
    _, env2 = FAMILIES[spec.family](poisoned_copy(system, env), windows, reps, BUDGET, **kw)
    for key in system.keys:
        assert (env.read_n[key] == env2.read_n[key]).all()
    assert np.isclose(env.estimate(), env2.estimate())


def test_no_lookahead_a3fe_rule(system):
    reps = list(range(system.R))
    _, est, env, start = a3fe_rule.run_one(system, 1e-3, reps)        # includes a3fe's own equilibration check
    _, est2, env2, start2 = a3fe_rule.run_one(poisoned_copy(system, env), 1e-3, reps)
    assert all((env.read_n[k] == env2.read_n[k]).all() and (start[k] == start2[k]).all() for k in system.keys)
    assert np.isclose(est, est2)


def test_no_lookahead_otf(system):
    reps = list(range(system.R))
    _, est, env, start = otf.run_one(system, reps, system.a3fe, cutoff=0.1, t_init=0.5)
    _, est2, env2, start2 = otf.run_one(poisoned_copy(system, env), reps, system.a3fe, cutoff=0.1, t_init=0.5)
    assert all((env.read_n[k] == env2.read_n[k]).all() and (start[k] == start2[k]).all() for k in system.keys)
    assert np.isclose(est, est2)


def test_js_convergence_check():
    rng = np.random.default_rng(0)
    same = rng.normal(size=2000)
    assert otf.js_converged(same, 0.1)[0]                                   # stationary: converged
    drift = np.concatenate([rng.normal(size=1000), rng.normal(3, 1, size=1000)])
    assert not otf.js_converged(drift, 0.1)[0]                              # halves differ: not converged
