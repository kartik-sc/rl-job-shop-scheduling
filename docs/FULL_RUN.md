# Full Protocol Run

`configs/protocol.toml` is frozen (hash `8434c2a4`). It trains 18 MaskablePPO runs: 3 regimes × 3 training seeds × {blind 2M, full 16M steps}. It then picks τ and checkpoints on the tuning split, tests on ta06–ta20 × 10 seeds, and writes every table and figure.

Expected time on this laptop: about 11–12 h of training (2 runs at once, ~2,000 steps/s each), then about 30 min of evaluation. Each run needs ~2.3 GB of RAM, and WSL has 7.8 GB, so keep `PARALLEL=2`.

## Before starting

- Windows: plugged in, sleep set to *Never* (Settings → System → Power).
- Keep at least one WSL terminal open for the whole run. WSL can stop the distro, and everything in it, once no terminal is attached.
- Commit or stash any changes first. The launcher refuses to run on a dirty tree, so every run records a clean commit.

## Start

```bash
cd /mnt/c/Users/kartik/aiml-el/rl-job-shop-scheduling && source ~/venvs/rajs/bin/activate
tmux new -s rajs
bash scripts/run_protocol.sh
```

To leave it running, detach from tmux with `Ctrl+B` then `D`. To get back to it, run `tmux attach -t rajs`. The launcher runs medium first, then high, then low.

If it crashes, is stopped with `Ctrl+C`, or the laptop reboots, run the same command again. Finished runs are skipped, and an unfinished run is moved to `runs/_aborted/` and restarted.

## Monitor

| What | Command / place |
|---|---|
| Live curves | `tensorboard --logdir runs/8434c2a4 --reload_interval 30` → http://localhost:6006 |
| Progress + ETA per run | `watch -n 60 python -m backend.training.status --protocol configs/protocol.toml` |
| Launcher events | `tail -f runs/8434c2a4/launcher/status.log` |
| One run's PPO table | `tail -f runs/8434c2a4/launcher/jobs/full_medium_s0.log` |
| RAM / load / disk (every 5 min) | `runs/8434c2a4/launcher/resources.log` |
| Static figures, any time | `python -m backend.evaluation.figures --protocol configs/protocol.toml` → `results/8434c2a4/figures/` |

## Everything that gets saved

| Path | Contents |
|---|---|
| `runs/8434c2a4/<mode>_<regime>_s<seed>/` | `config.json` (protocol, commit, package versions), `progress.csv` (every logged scalar, every rollout), `monitor.csv` (every training episode), TensorBoard events, 10 checkpoints, `final.zip` |
| `runs/8434c2a4/launcher/` | `status.log`, `resources.log`, `jobs/*.log` (stdout PPO tables), `selection.log`, `evaluate.log`, `aggregate.log`, `figures.log`, environment + `pip freeze` per start, a copy of the protocol |
| `results/8434c2a4/` | `selection.json`, `tune/*.csv` (every tuning episode), `episodes/*.csv` (every test episode), `reference.csv`, `summary.csv`, `paired.csv`, `paired_holm.csv`, `logs/*.json` (dashboard episodes, including real PPO) |
| `results/8434c2a4/figures/` + `report.md` | All figures and tables. Redraw them from the CSVs above with `backend.evaluation.figures`, so they never need backing up separately. |

## What the results test

- **H1**: full PPO has a lower gap than blind PPO in each regime.
- **H2**: full PPO vs threshold + SPT.
- **H3**: the full − blind difference grows from low to high failure rates.

The unit is the test instance (n = 15). CIs are 95% bootstrap over instances. p-values come from a Wilcoxon signed-rank test and are Holm-adjusted across the paired table (`paired_holm.csv`). Training-seed spread is in `variant_sd_gap`.

The PPO training here uses the synthetic failure engine, not the C-MAPSS risk model.
