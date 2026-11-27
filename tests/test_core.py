"""Unit tests that need no recorded data."""
import numpy as np

from fera.estimators import trapezoid_weights
from fera.policies import registry
from fera.replay import proportional_targets


def test_trapezoid_exact_for_linear():
    x = np.array([0.0, 0.1, 0.35, 0.8, 1.0])
    assert np.isclose(trapezoid_weights(x) @ (3 * x + 2), 1.5 + 2)


def test_proportional_targets_spends_budget_and_respects_bounds():
    rng = np.random.default_rng(0)
    for _ in range(200):
        n = rng.integers(2, 40)
        score = rng.gamma(1.0, size=n) * (rng.random(n) > 0.2)      # some windows score 0
        have = rng.random(n)
        cap = have + rng.random(n) * 3
        budget = rng.uniform(have.sum(), cap.sum() * 1.2)
        t = proportional_targets(score, have, cap, budget)
        assert np.all(t >= have - 1e-9) and np.all(t <= cap + 1e-9)
        assert np.isclose(t.sum(), min(budget, cap.sum()), rtol=1e-6)


def test_proportional_targets_is_proportional_when_unconstrained():
    score = np.array([1.0, 2.0, 3.0])
    t = proportional_targets(score, np.zeros(3), np.full(3, 100.0), 12.0)
    assert np.allclose(t, [2, 4, 6])


def test_registry_labels_unique():
    labels = [s.label for s in registry()]
    assert len(labels) == len(set(labels))


def test_checkpoint_snapping():
    """Trace records a checkpoint when spending is within 0.5% of it (657 ns for 660 ns); the
    evaluation must map that row onto the checkpoint, not drop it."""
    from fera.evaluation import at_checkpoints
    rows = np.array([[99.3, -1.0], [657.0, -2.0]])
    est = at_checkpoints(rows, np.array([100.0, 660.1, 905.0]))
    assert np.isclose(est[0], -1.0, atol=0.01) and np.isclose(est[1], -2.0) and np.isnan(est[2])
