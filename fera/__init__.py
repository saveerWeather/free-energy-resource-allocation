"""fera: free-energy resource allocation.

Replay-based comparison of policies that decide how to spend simulation time across the
lambda windows of an alchemical absolute binding free energy calculation.

    from fera import load, System, Replay
    s = System(load("data/mdm2_pip2_5ns"))
    s.reference()                       # dG_bind from every recorded sample

Modules
    data         read recorded tapes (dH/dlambda and reduced energies) into arrays
    estimators   TI, MBAR, the per-stage hybrid estimator, thermodynamic-cycle bookkeeping
    replay       the environment policies act in: reading tape prefixes costs simulation time
    policies     one module per allocation policy, plus a registry of every configuration run
    evaluation   held-out scoring of policy runs and paired comparisons
    figures      every figure in the README and the walkthrough notebook
"""
from .data import load, KT
from .estimators import System, trapezoid_weights
from .replay import Replay, Trace

__all__ = ["load", "KT", "System", "trapezoid_weights", "Replay", "Trace"]
