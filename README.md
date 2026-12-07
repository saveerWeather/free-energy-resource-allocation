# How Long, and How Many? A Bandit for Allocating Simulation Time in Binding Affinity Calculations

Saveer Jain, 2026.

Alchemical free energy calculations estimate how tightly a drug binds its protein. The drug's interactions are switched off in small steps (λ windows), and each window is a separate molecular dynamics simulation. On a fixed compute budget, two decisions matter:
- **how long** to run each simulation, to reduce noise;
- **how many** independent copies (replicates) to run, to sample more protein shapes.

Every new replicate also starts out of equilibrium, so its early data is biased.

The repository compares three ways to spend that budget:
- **a3fe** (Clark et al., 2024): gives more time to λ windows whose replicates disagree.
- **Koby et al. (2025):** run-by-run equilibration detection and a stopping rule.
- **A run-aware multi-armed bandit (UCB), this project:** at every λ window it either extends a replicate or starts a new one. It picks whichever lowers a predicted error the most. That error combines replicate disagreement, noise within each replicate, and an estimate of the equilibration bias still left in the data.

**This repository contains the code, configs and analysis results. It does not contain the simulation recordings** (about 2 GB per protein). The sections below show how to regenerate them.

## Layout

| Path | What it is |
|---|---|
| `sims/` | Simulation pipeline: system preparation (`prep.py`), running every window (`run.py`), and unattended GPU-pod scripts |
| `configs/` | One YAML per system: λ grids, replicates, ns per recording, equilibration time |
| `fera/` | Analysis package: loading recordings, estimators (MBAR/TI), the replay environment, and every allocation policy (`fera/policies/`) |
| `scripts/` | Run all policies (`run_policies.py`), compute the scoring answer (`reference_equilibrated.py`), and make the results tables (`results_tables.py`) and the bandit's allocation grids (`bandit_allocation.py`) |
| `results/` | Saved policy outcomes and scoring answers (small, derived files), so the tables can be inspected without the recordings |
| `tests/` | Tests for the estimators and replay; they skip automatically when `data/` is absent |

## Method in brief

- **Recordings.** Four replicates of every λ window, recorded once at full length:
  - MDM2–Pip2 and T4 lysozyme–benzene: 5 ns per replicate, bound and free legs, 90 windows;
  - toluene: free leg only, 2 ns per replicate.

  The setup follows a3fe 0.5.0's protocol: its system preparation, SOMD (OpenMM) settings with 4 fs steps and hydrogen mass repartitioning at 25 °C, and its shipped MDM2 and T4L inputs. Two changes: 1 ns ensemble equilibration per replicate (a3fe's default is 5 ns), and a denser λ grid (a3fe's grid plus midpoints).
- **Replay.** Instead of re-simulating, a policy reads the recordings in time order and pays only for the samples it reads. Every policy sees identical data.
- **Estimator.** The same for every policy and for the answer: MBAR for the restrain and vanish stages, TI for the discharge stage (too little overlap between its windows for MBAR), on a3fe's λ grid.
- **Scoring.** Error is |estimate − answer| in kcal/mol, at matched budgets. The answer uses all recorded data after removing each recording's automatically detected unequilibrated start (pymbar).
  - a3fe and Koby take no budget: each of their points is a complete run at one setting (a3fe's C, Koby's cutoff).
  - The bandit is therefore evaluated at exactly those budgets.
- **Tuning.** The only bandit setting, the UCB constant c = 1, was chosen on toluene. T4 lysozyme and MDM2 were then run once, unchanged.

### Run-aware bandit (`fera/policies/runs_bandit.py`)

```
Input: budget B; UCB constant c = 1
1. Read 0.2 ns of one replicate at every λ window; at every 4th window ("scouts") read 1.5 ns so equilibration drift is visible.
2. While budget remains:
3.   For every window k, estimate from the data read so far:
       disagreement between replicates σ²_b,k; noise within each replicate σ²_w,k (pymbar);
       equilibration bias A_k (first-half minus second-half average of each run, pooled over the scout windows).
4.   UCB: multiply σ²_b,k by 1 + c·sqrt(ln N / N_k), so windows tried less look more valuable.
5.   Predicted error = Σ_k w_k² (σ²_b,k / n_k + σ²_w,k / T_k) + (Σ_k s_k w_k n_k A_k / T_k)²
       (w_k: window weight in the integral; n_k: replicates; T_k: ns read; s_k = ±1 by leg)
6.   For every window, compare two moves: extend a replicate by 0.1 ns, or start a new one (up to 4).
7.   Make the move that lowers the predicted error most.
8. Compute ΔG from everything read (no data discarded).
```

The a3fe and Koby re-implementations are in `fera/policies/a3fe_rule.py` and `fera/policies/otf.py`. Where the authors' own code can run on recorded data, `fera/policies/_upstream.py` calls it directly: a3fe's equilibration check, and Koby et al.'s `check_convergence`. It finds that code through environment variables (see below). Otherwise it falls back to the re-implementation.

## Results

Errors in kcal/mol, at the budgets where a3fe's own runs ended. The bandit was stopped at the same budgets. Regenerate with `python scripts/results_tables.py`.

| MDM2: budget (ns) | a3fe | bandit |
|---|---|---|
| 81 | 3.79 | **2.37** |
| 122 | 0.47 | **0.13** |
| 213 | 2.65 | **0.24** |
| 381 | 1.05 | **0.80** |

| T4 lysozyme: budget (ns) | a3fe | bandit |
|---|---|---|
| 65 | **0.85** | 0.96 |
| 108 | **0.11** | 0.66 |
| 172 | 0.24 | **0.22** |
| 295 | 0.49 | **0.10** |

- **Koby et al.'s method** can't produce an answer below about 312 ns (1.5 ns × every window and replicate). At its first possible run, its error was 2.62 on MDM2 and 0.16 on T4L.
- **The bandit chose a different strategy on each system** (`scripts/bandit_allocation.py`).
  - On MDM2, which equilibrates slowly, it kept **one replicate per λ** and ran it longer.
  - On T4 lysozyme and toluene it opened about **3.5 replicates per λ**.
  - No fixed strategy does well on both: one replicate per λ is near the best on MDM2 and the worst method on T4L.

**Limitations.**
- Three small systems and one set of recordings, so each result is a single realisation with no error bars.
- The answer itself is uncertain by about 0.1–0.3 kcal/mol.
- Each protein cost about two GPU-days to record.

## Reproducing

### 1. Run the simulations (GPU)

```bash
conda env create -f environment.yml          # BioSimSpace/Sire (SOMD, OpenMM), GROMACS, AmberTools, a3fe deps
conda activate fera
git clone https://github.com/michellab/a3fe.git && git -C a3fe checkout 0.5.0 && pip install --no-deps -e a3fe
# (sims/pod_setup.sh does all of this on a fresh GPU pod)

python sims/prep.py configs/mdm2_5ns.yaml    # equilibrate replicates, find restraints, write one SOMD folder per (leg, stage, λ, replicate)
python sims/run.py  configs/mdm2_5ns.yaml --jobs 1 --rep 1    # run every folder (resumable); one replicate per GPU works well
```

- **Systems and configs:**
  - `configs/t4l.yaml`: T4 lysozyme–benzene;
  - `configs/toluene.yaml`: toluene in water, built from SMILES.
- **Unattended pods:** `sims/overnight.sh` runs prep and then run.py on a GPU pod and stops the pod when finished. `sims/pods.sh` pushes code to rented pods and pulls the recordings back with rsync.
- **Where the recordings land:** each run writes its ∂U/∂λ and reduced-energy recording into `data/<system>/`. The `fera` loader (`fera/data.py`) reads that layout together with the `manifest.json` that prep writes.

### 2. Analyse (CPU, any laptop)

```bash
pip install -r requirements-analysis.txt
python scripts/run_policies.py                 # replay every policy on every system -> results/<system>/policy_runs.pkl
python scripts/reference_equilibrated.py       # the scoring answer -> results/<system>/reference_equilibrated.json
python scripts/results_tables.py               # the tables above
python scripts/bandit_allocation.py            # where the bandit spent its budget
pytest -q tests
```

**Optional: the original authors' code.** Clone it into `external/`, or point the environment variables `A3FE_SRC` and `KOBY_SRC` at it:
- a3fe: <https://github.com/michellab/a3fe> (package dir `a3fe/`);
- Koby et al.: <https://github.com/MGKurnikovaGroup/otf_general_public>.

If neither is present, `fera` uses its own line-by-line re-implementations.

## References

- Mey, A. S. J. S., et al. (2020). Best practices for alchemical free energy calculations. *Living Journal of Computational Molecular Science, 2*(1), 18378. https://doi.org/10.33011/livecoms.2.1.18378
- Clark, F., Robb, G. R., Cole, D. J., & Michel, J. (2024). Automated adaptive absolute binding free energy calculations. *Journal of Chemical Theory and Computation, 20*(18), 7806–7828. https://doi.org/10.1021/acs.jctc.4c00806
- Koby, S. B., Gutkin, E., Patel, S., & Kurnikova, M. G. (2025). Automated on-the-fly optimization of resource allocation for efficient free energy simulations. *Journal of Chemical Information and Modeling, 65*(10), 4932–4951. https://doi.org/10.1021/acs.jcim.4c02107
- pymbar: https://github.com/choderalab/pymbar
