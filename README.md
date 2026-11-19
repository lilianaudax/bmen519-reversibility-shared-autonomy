# Reversibility-aware shared autonomy for myoelectric prostheses

BMEN 519 project. Offline study of **who should decide (the prosthesis or the
user) when the gesture classifier is unsure**, using the reversibility of the
requested action as the criterion. Validated on all 40 subjects of Ninapro DB2.

**Result in one line:** handing low-confidence *irreversible* decisions back to
the user (the `escalate` policy) cut dropped objects from 17% to 2% of trials
and raised simulated task success from 44% to 51% (Random Forest, 40 subjects,
p < 0.001). Full results: `results_real/` and the results report.

---

## 1. Setup

Python 3.12 with the packages in `requirements.txt` (tested versions pinned):

```bash
conda create -n emgpro python=3.12 -y && conda activate emgpro
pip install -r requirements.txt
```

## 2. Data (not included)

Ninapro DB2 (40 intact-limb subjects, 12 Delsys Trigno electrodes, 2 kHz) is
available from the Ninapro website (ninapro.hevs.ch) after registration; it is
~17 GB and is not redistributed here. Place the files anywhere under one folder,
in any sub-folder layout, e.g.

```
data/real_data/DB2_s1/S1_E1_A1.mat
data/real_data/DB2_s1/S1_E2_A1.mat
...
```

Only exercises E1 and E2 are used. Subjects missing a file are skipped with a
message. To test the pipeline without the real data:
`python scripts/make_synthetic.py` (writes fake DB2-format files to
`data/synthetic/`; numbers from them mean nothing).

## 3. Reproduce everything

```bash
bash run_all.sh data/real_data results_real 4     # data dir, output dir, parallel jobs
```

or step by step:

| Step | Command | Time (40 subjects, 4 jobs) | Main outputs |
|---|---|---|---|
| Main study: 4 policies x 10 conditions | `python scripts/run_commit_study.py --data-dir data/real_data --out results_real --jobs 4` | ~10 min | `commit_summary.md`, `commit_selected_by_subject.csv`, `commit_sweep.csv`, `plots/tradeoff_*`, `plots/lowconf_*` |
| Classifier accuracy, calibration, baseline controllers | `python scripts/run_experiment.py --data-dir data/real_data --out results_real --jobs 4` | ~5 min | `summary.md`, `classification.csv`, `closed_loop.csv`, `plots/reliability_*`, `plots/risk_coverage_*`, `plots/box_blocks_*` |
| Sensitivity analysis | `python scripts/run_sensitivity.py --data-dir data/real_data --out results_real --jobs 4` | ~10 min | `sensitivity_summary.md`, `sensitivity.csv`, `plots/sensitivity_*` |
| Statistics (from the CSVs, seconds) | `python scripts/run_stats.py --results results_real` | <1 min | `stats_summary.md`, `stats_primary.csv`, `stats_by_condition.csv` |
| Paper figures (from the CSVs) | `python scripts/make_figures.py --results results_real --out figures` | <1 min | `figures/fig1..5`, `figures/figS1..S4` |

Common options for the three data scripts: `--subjects all` (default) or e.g.
`--subjects 1 2 3`; `--models lda rf`; `--conditions clean fatigue ...`;
`--jobs N`; `--force` (recompute cached subjects).

**Caching / resume.** Each subject's results are saved in
`<out>/per_subject/` as soon as that subject finishes. Re-running skips
finished subjects, so a crash loses nothing and adding subjects only processes
the new ones. A cached subject is reused only if it was made with the same
models, conditions, policies and settings; otherwise it is recomputed.

All randomness is seeded (per subject), so re-runs give identical numbers.

## 4. Code map

```
emgpro/
  config.py        the problem definition: channels, windows, the 9 gestures,
                   repetition splits, cost matrix, controller + escalation settings
  data.py          DB2 loading, label mapping, rest-period handling, windowing,
                   subject discovery
  features.py      time-domain features per channel (logMAV, logWL, ZC, SSC, logRMS)
  models.py        LDA / Random Forest / MLP classifiers
  calibration.py   bias-corrected temperature scaling; ECE, NLL, risk-coverage
  corruptions.py   simulated degradations: electrode shift, gain drift, dropout,
                   lift-off, powerline noise, motion artefacts, fatigue, combined
  commit.py        THE CONTRIBUTION: confirm / abandon / undo / ask-the-user
                   controller with the uniform, reversible, tentative and escalate policies
  commit_eval.py   task streams (rest-grasp-hold-release), simulated user,
                   proposal scoring and trial outcomes
  decision.py      older baseline controllers (argmax, vote, threshold, cost-aware)
  simulate.py      pseudo-online replay and simulated Box and Blocks for the baselines
  runner.py        multi-subject running: discovery, per-subject cache, parallelism
  plots.py         plotting helpers
  synthetic.py     synthetic DB2-format data for testing
scripts/
  run_commit_study.py   main study
  run_experiment.py     classification + calibration + baseline controllers
  run_sensitivity.py    one-at-a-time sensitivity analysis
  run_stats.py          paired statistics (Wilcoxon, Holm, effect sizes, bootstrap CIs)
  make_figures.py       publication figures
  make_synthetic.py     synthetic test data
```

## 5. Key settings (all in `emgpro/config.py`)

| Setting | Value |
|---|---|
| Window / step | 200 ms / 50 ms (20 decisions per second) |
| Gesture classes | REST, OPEN (5), POWER (18), TRIPOD (30), TIP_PINCH (32), LATERAL (34), POINT (7), SUPINATE (9), PRONATE (10) — DB2 global movement ids |
| Splits (repetitions) | train 1, 3, 4 · calibrate 6 · test 2, 5 |
| Costs | drop 20, regrip 10, wrong move while free 2, wrist rotation while holding 2, spurious move 1, delay 0.5 per window; miss cost lambda = 2 |
| Holding | a closed grasp counts as holding (irreversible to leave) after 300 ms |
| Escalation | prompt after 500 ms of persistent request with mean evidence >= 0.3; answer after 600 ms; P(detect confirm) 0.9; P(false confirm) 0.05; 2 s cooldown; prompt cost 1 |

## 6. Limitations

Offline, simulated evaluation: intact-limb subjects (amputee check: Ninapro
DB3), simulated degradations on single-session data (between-day drift: DB6),
a simulated user's confirmation, and no closed-loop adaptation. See the
results report for details.
