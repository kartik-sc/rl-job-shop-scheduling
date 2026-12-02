# Evidence for the RAJS report and paper

Every figure, table and log needed to write up Risk-Aware Job-Shop Scheduling (RAJS).
Figures come as a 300 dpi PNG (report, slides) and a vector PDF of the same name (IEEE
paper, `\includegraphics`). Tables come as CSV and, where marked, as booktabs LaTeX (`.tex`,
needs `\usepackage{booktabs}`).

Regenerate everything from saved results:

```bash
python -m backend.evaluation.figures --protocol configs/protocol.toml   # final run figures
python -m backend.evaluation.figures --protocol configs/pilot.toml      # pilot run figures
python -m backend.evaluation.evidence                                   # this folder
```

The builder reads only CSV and JSON: committed risk-layer results, `results/demo`, and
`results/<protocol hash>`. It does not retrain anything. This README is written by hand
and the builder never overwrites it.

## Read this first: which health model produced which result

| Folder | Health model behind the numbers | Policies |
|---|---|---|
| `01_risk_model` | C-MAPSS FD001/FD003, Kaul's detectors and calibrators | none (risk layer only) |
| `02_cmapss_baselines` | C-MAPSS, replayed from Kaul's calibration-engine output | SPT, LPT, FIFO, Threshold+SPT |
| `03_final_run` | **synthetic** engine (`engine = "synthetic"` in the frozen protocol) | all six, including both PPO agents |
| `04_pilot_run` | synthetic | all six, medium regime only |

The PPO results (H1–H3) were trained and tested on the synthetic health model. The C-MAPSS
model drives only the rule baselines in `02`. The two risk scales differ (see
`01_risk_model/health_models_compared`), so tau values and maintenance rates do not transfer
between `02` and `03`.

## 01_risk_model: anomaly detection and calibration (C-MAPSS)

Source: the risk layer's committed results (`results/`, `results/calibration_experiments/`,
`results/feature_analysis/`). The trained pickles and raw data are git-ignored and were not
needed.

| Figure | Shows |
|---|---|
| `anomaly_score_vs_rul` | Phase 1 OC-SVM and IForest scores against true RUL on the 120 fit engines (median and IQR): both rise as engines degrade, separately for FD001 and FD003 |
| `feature_ranking` | Top 15 raw sensors by composite score (Spearman ρ and Cohen's d), fit split |
| `calibration_curves` | The production calibrators (A_ds_iso): one isotonic score-to-RUL map per detector and dataset, over the calibration cycles |
| `rul_mae_by_bin` | RUL MAE by true-RUL bin for the five calibration configurations, per detector and dataset |
| `risk_vs_true_rul` | Risk score against true RUL for the 40 calibration engines (OC-SVM, A_ds_iso) |
| `risk_trajectories` | Risk over normalised engine life, one line per calibration engine, median in black |
| `health_models_compared` | Synthetic engine risk against C-MAPSS risk over engine life |

Tables: `tables/near_failure_mae.{csv,tex}` (MAE at true RUL 0–20 by configuration),
`calibration_engines.csv` (the 40 engines served to the simulator), and copies of the
experiment summaries. `reports/` holds the risk layer's own write-ups.

Key numbers (near-failure MAE, A_ds_iso): OC-SVM 3.7 cycles on FD001 and 12.0 on FD003;
IForest 5.9 and 11.5. Phase 1 shared calibration gave 23.8 and 42.5 for OC-SVM on the same
scores.

## 02_cmapss_baselines: rules on the real health model

Source: `python -m backend.evaluation.demo` (`results/demo`). Instances ta06 (15x15), ta11
(20x15) and ta21 (20x20); low, medium and high regimes; test seeds 2000–2009, the same seeds
for every policy. Tau per regime was chosen on the protocol's tuning seeds and training
instances (0.85, 0.65, 0.55).

| Figure | Shows |
|---|---|
| `makespan` | Mean makespan ± sd over 10 seeds per instance, regime and policy |
| `breakdowns`, `maintenances` | Mean breakdowns and maintenances per episode |
| `schedules_ta06_medium` | Gantt charts for one episode (seed 2000), all four rules on the same failures |
| `risk_ta06_medium_threshold_spt` | Observed risk per machine over that episode, with maintenance and breakdown marks |

Tables: `tables/baselines.{csv,tex}`, plus `summary.csv`, `episodes.csv` (all 360 episodes)
and `tau_selection.csv`. `logs/` holds the four schema-valid event logs the dashboard serves.

Key numbers: Threshold+SPT has the lowest mean makespan in every cell. On ta06 it gives
1654 / 1729 / 2530 against SPT's 1815 / 2303 / 3389 (low / medium / high).

## 03_final_run: the full protocol (synthetic health model)

Source: `configs/protocol.toml`, sha256 `8434c2a4…` (`protocol/sha256.txt`). 15 Taillard test
instances (ta06–ta20) x 10 seeds, three regimes, three PPO training seeds per mode. Blind
PPO trained for 2M steps and full PPO for 16M. `report.md` holds every table, with
provenance.

| Figure | Shows |
|---|---|
| `figures/training_reward`, `training_breakdowns`, `training_maintenances`, `training_episode_length` | PPO training curves per regime, full against blind, every seed |
| `figures/diagnostics_{low,medium,high}` | Every SB3 training scalar (losses, KL, entropy, fps) |
| `figures/selection_tau` | Tuning gap against tau for Threshold+SPT |
| `figures/selection_checkpoints` | Tuning gap per PPO checkpoint, with the chosen one ringed |
| `figures/test_gap`, `test_breakdown_rate`, `test_maintenance_share` | Test mean and 95% CI per policy and regime |
| `figures/test_by_size`, `test_per_instance` | Gap by instance size and per instance |
| `figures/paired` | Paired differences with 95% CIs and Holm-adjusted p |
| `schedules/schedules_ta06_{regime}` | Gantt charts for ta06, seed 2000: Threshold+SPT, full PPO, blind PPO and SPT |
| `schedules/risk_ta06_{regime}_full_ppo` | Full PPO's observed risk per machine with maintenance and breakdown marks |

Tables: `tables/test_summary.{csv,tex}` (gap, breakdowns per 100 operations and maintenance
share, all with 95% CIs) and `tables/paired_gap.{csv,tex}`. Raw: `summary.csv`, `paired.csv`,
`paired_holm.csv`, `reference.csv` (best-known makespans) and `selection.json`.

Results (gap to best-known makespan, mean over 15 instances, low / medium / high):

| Policy | low | medium | high |
|---|---|---|---|
| Threshold+SPT | 0.362 | 0.458 | 0.921 |
| Full PPO | 0.500 | 0.684 | 1.311 |
| FIFO | 0.591 | 1.041 | 1.911 |
| SPT | 0.615 | 1.100 | 1.954 |
| Blind PPO | 0.661 | 1.160 | 2.039 |
| LPT | 0.775 | 1.281 | 2.287 |

- **H1 holds.** Full PPO beats blind PPO in every regime: gap difference −0.161 / −0.476 /
  −0.728, Holm p = 0.0016 in each.
- **H3 holds.** That advantage grows as failures become more frequent.
- **H2 fails.** Threshold+SPT beats full PPO by +0.138 / +0.226 / +0.391 (Holm p = 0.0016).
- **Full PPO over-maintains.** Its maintenance share is 0.18 / 0.17 / 0.15 against
  Threshold+SPT's 0.016 / 0.051 / 0.091, yet it still breaks down more (0.09 / 0.78 / 3.49 per
  100 operations against 0.06 / 0.13 / 1.37).
- **Blind PPO** is worse than FIFO and SPT in every regime.

## 04_pilot_run: budget pilot

Source: `configs/pilot.toml` (`67b059fc…`): medium regime only, two training seeds, 200k
steps, five test seeds. Its own header says it is for tuning the budget, not for reporting.
Use it only to justify the final budgets.

## 05_verification

`test_results.txt` holds the test-suite result for this commit, with every skip explained.
`package_versions.txt` holds the library versions used.

## Caveats to state in the paper

1. **Health model.** The headline PPO comparison uses the synthetic engine, not C-MAPSS (see
   above).
2. **Risk-layer metrics are in-calibration.** They are computed on the 40 engines that
   fitted the calibrators. The 40 held-out test engines were never scored, so the
   simulator's `test` pool is empty for C-MAPSS.
3. **C-MAPSS risk has a high floor.** A fresh engine already reads about 0.6, so a tau below
   that maintains after nearly every operation. In `02`, the high regime's tau of 0.55 does
   exactly that.
4. **Tuning and evaluation share engines in `02`.** Tau was tuned and evaluated on the same
   40 calibration engines, with different seeds.
5. **Logs differ by source.** The C-MAPSS logs are filtered to the committed event schema
   (no `repair_end`; no risk updates while a machine is down). The final-run logs are the
   simulator's raw events. The Gantt builder reads both.
6. **The phase 3 write-up disagrees with its own data.** In
   `01_risk_model/reports/phase3_calibration_results.md`, the MAE tables for the 51–100 and
   >100 bins (and the overall MAE) do not match the committed
   `rul_errors_by_bin_*.csv` and per-cycle predictions. For example, OC-SVM FD001 51–100 is
   45.6 in the data and 55.8 in the write-up. The near-failure bin agrees. The figures here
   use the data.
