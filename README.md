# Where should the simulation time go?
### Adaptive allocation of compute in alchemical binding free energy calculations

*AA228/CS238 (Decision Making under Uncertainty), Stanford · Saveer Jain*

Computing how tightly a drug binds its protein target is usually done with **alchemical free energy
calculations**: the drug's interactions are switched off gradually along a parameter λ, and the path is split
into a few dozen independent simulations ("λ windows"). Windows differ enormously in how noisy they are, so with
a fixed compute budget the key decision is **which window to simulate next**. This is a sequential decision
problem under uncertainty, since every extra nanosecond also tells you how noisy that window is.

This project records every window of two protein–ligand systems once, at full length (**720 simulations, 3.6 μs
total**), and replays those recordings to eight allocation policies:
- uniform allocation,
- Neyman allocation,
- a SAMTI-style rule,
- the automated tool a3fe's own adaptive rule,
- a Gaussian-process policy,
- Thompson sampling,
- UCB,
- a drift-aware UCB.

Every policy sees identical data, and each is scored against a replicate it never saw.

<p align="center"><img src="figures/thermodynamic_cycle.png" width="680"></p>

## Results

<p align="center"><img src="figures/summary_heldout.png" width="900"></p>

*Held-out mean squared error of every policy, with settings tuned on MDM2 and frozen for T4L, averaged over
budgets of 100–700 ns. Large dots are the mean over 4 folds (filled: a3fe's λ grid, hollow: the denser grid);
small dots are individual folds; the dotted line is the noise floor of the held-out reference. Lower is better.*

1. **No adaptive policy beat a3fe's built-in rule.** On the charged MDM2–Pip2 system, a3fe's rule and a
   drift-aware UCB tie for best, and the order depends on which reference grid is used. On the held-out T4
   lysozyme system, every policy is statistically indistinguishable from every other.
2. **On the hard system, the error is bias, not noise.** Estimates from the first 1–2 ns of each simulation are
   too negative by up to ~5 kcal/mol, because each partly switched-off window is still relaxing after its λ is set. A longer equilibration would not remove this; it is inherent to each window. Variance-based policies cannot see
   this. A policy that spreads its budget thinly over many windows reads only that early, biased part of each
   one. For every policy family except the GP, reading **fewer windows more deeply** beat reading more windows
   on MDM2.
3. **The estimator matters before the allocation does.**
   - On MDM2's vanish stage, thermodynamic integration is off by ~8 kcal/mol per leg.
   - MBAR is unreliable on its charge-removal stage, where neighbouring windows overlap by only 0.001.
   - A per-stage hybrid (TI for discharge, MBAR elsewhere) is required.
4. **Discarding burn-in helps the policies that read shallowly but doesn't change the ranking.** Re-running
   every policy with the first 0.25–1 ns of each window dropped from the estimate roughly halves the error of
   thin-spreading policies. It shrinks, but doesn't remove, the advantage of a3fe's grid, and still nothing
   beats a3fe's rule.
5. **The size of the null result.** With 4 replicates, improvements smaller than about a quarter of a3fe's
   mean squared error could not have been detected even for the most precisely measured policy. For most
   policies only differences as large as the error itself were detectable. Paired confidence intervals are
   in the notebook.

<p align="center"><img src="figures/burn_in.png" width="820"></p>

*Top: ΔG_bind using only the first t ns of every simulation, which is what a policy reading t ns per window
sees. Bottom: ΔG_bind from equal 0.5 ns slices. The earliest slice is the most negative, and MDM2 also wanders
on nanosecond timescales.*

### Is this trustworthy?
The [walkthrough notebook](notebooks/walkthrough.ipynb) audits every step.
- **Data:** all 720 recordings are complete, and the stored energies agree with the recorded gradients
  (r ≥ 0.94).
- **Sample spacing:** the MBAR stride exceeds the correlation time.
- **Replay:** reading everything reproduces the reference exactly.
- **No lookahead:** every policy makes identical decisions when all unread data is replaced with garbage
  (also enforced in `tests/`).
- **Reproducibility:** saved runs are reproduced exactly.
- **Scoring:** results use **held-out scoring**, not in-sample scoring. An in-sample reference contains the
  very samples a policy reads, so its error goes to zero by construction. Several numbers from an earlier
  in-sample version of this analysis did not survive and are listed as retracted in the notebook.
- **Limitation:** the absolute T4L answer (−10.7 kcal/mol) is ~5.5 kcal/mol from experiment, most likely
  because of protocol and force-field choices. The allocation question compares policies
  against this protocol's own converged answer, so it is unaffected. The absolute values are not affinity
  predictions.

## How it works

| | |
|---|---|
| **Systems** | MDM2–Pip2 (charged ligand; development) and T4 lysozyme L99A–benzene (held-out test), both a3fe example systems |
| **Recording** | a3fe 0.5.0 setup; SOMD/OpenMM on rented RTX 4090s; 90 λ windows × 4 replicates × 5 ns per system, a sample every 4 ps |
| **Grids** | a3fe's default λ windows, plus the midpoint of every vanish-stage pair (20 → 39 windows) to test whether more windows help |
| **Replay** | running a window for t more ns = reading the next t ns of its recording; cost = ns read |
| **Estimator** | TI for discharge, MBAR (pymbar 4) for restrain and vanish; legs combined exactly as in a3fe |
| **Scoring** | each policy runs on 3 replicates and is scored against the 4th; E[(X − Y)²] = MSE + Var(Y), so rankings are unbiased |
| **Protocol** | tuning parameters chosen on MDM2 only, then frozen for T4L |

<p align="center"><img src="figures/allocation_mdm2.png" width="820"></p>

*Where each policy spends 300 ns on MDM2. The policies behave very differently; what matters is whether that
helps.*

## Repository layout

```
fera/                    the analysis library ("free-energy resource allocation")
  data.py                read recorded simulations into arrays
  estimators.py          TI, MBAR, the hybrid estimator, thermodynamic-cycle bookkeeping
  replay.py              the environment policies act in
  policies/              one module per policy:
                         uniform, neyman, samti, a3fe_rule, gp, thompson, ucb (+ _arms, shared bandit code)
  evaluation.py          held-out scoring, tuning, paired tests
  diagnostics.py         data and estimator checks (overlap, correlation, drift, lookahead poisoning)
  figures.py             every figure, one consistent style
scripts/
  run_policies.py        run every policy configuration on every replicate subset -> results/
  make_figures.py        regenerate figures/
notebooks/
  walkthrough.ipynb      the full story: physics, data, estimators, every policy, evaluation, audit
  toluene_pilot.ipynb    the earlier toluene-in-water pilot that the pipeline was built on
tests/                   unit tests + replay correctness and no-lookahead tests on the real data
results/                 policy runs (small; enough to rebuild every evaluation figure)
figures/                 the README figures (generated by scripts/make_figures.py)
sims/, configs/          the recording pipeline: system preparation and SOMD runs on rented GPUs
```

## Reproducing

```bash
pip install -r requirements-analysis.txt     # numpy, scipy, pymbar 4, matplotlib, jupyter, pytest

python scripts/make_figures.py --results     # evaluation figures from results/ (no simulation data needed)
pytest tests                                 # unit tests; replay tests run if data/ is present
```

The recorded simulations (~600 MB per system) are not in git. With them in `data/<system>/`:

```bash
python scripts/run_policies.py               # ~2 min per system on 14 cores -> results/
python scripts/make_figures.py
jupyter nbconvert --execute --to notebook --inplace notebooks/walkthrough.ipynb
```

Recording them from scratch uses the conda environment in `environment.yml` (a3fe, BioSimSpace, SOMD):
`sims/prep.py configs/<system>.yaml` builds and equilibrates the system, and `sims/run.py` runs every window.
`sims/pods.sh` drives a fleet of rented GPUs.

## References
- F. Clark, G. R. Robb, D. J. Cole, J. Michel. Automated adaptive absolute binding free energy calculations. *J. Chem. Theory Comput.* 20, 7806 (2024). [a3fe]
- M. R. Shirts, J. D. Chodera. Statistically optimal analysis of samples from multiple equilibrium states. *J. Chem. Phys.* 129, 124105 (2008). [MBAR]
- A. Morton, W. A. Baase, B. W. Matthews. Energetic origins of specificity of ligand binding in an interior nonpolar cavity of T4 lysozyme. *Biochemistry* 34, 8564 (1995).
