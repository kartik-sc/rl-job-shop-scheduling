"""Collect every figure and table a report or paper needs into ``evidences/``.

    python -m backend.evaluation.evidence [--out evidences]

Reads only saved CSV and JSON: the risk layer's committed results, the
real-health-model baselines (``results/demo``), and the final and pilot
protocol runs (``results/<hash>``, redrawn first with
``python -m backend.evaluation.figures``). Every figure is written twice: a
300 dpi PNG and a vector PDF. Tables are copied as CSV and also written as
booktabs LaTeX. ``evidences/README.md`` is maintained by hand and never
overwritten.
"""

import argparse
import json
import shutil
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from backend.env.risk_adapter import cmapss_engines, predictions_path
from backend.evaluation.figures import COLORS, INK, MUTED, quiet, save
from backend.risk import synthetic
from backend.training.protocol import REPO_ROOT, load_protocol

RESULTS = REPO_ROOT / "results"
FINAL_PROTOCOL = REPO_ROOT / "configs" / "protocol.toml"
PILOT_PROTOCOL = REPO_ROOT / "configs" / "pilot.toml"
DATASETS = ("FD001", "FD003")
DETECTORS = ("ocsvm", "iforest")
CAL_CONFIGS = ("Baseline_P1", "A_ds_iso", "B_anchored", "C_piecewise", "D_quantile_25")
RUL_BINS = ("0–20", "21–50", "51–100", ">100")
DATASET_COLORS = {"FD001": "#2a78d6", "FD003": "#eb6834"}
CONFIG_COLORS = dict(zip(CAL_CONFIGS, ("#c3c2b7", "#2a78d6", "#7fb0e8", "#898781", "#eda100"), strict=True))
SCHEDULE_COLORS = {"op": "#d9d8d0", "lost": "#898781", "maintenance": "#eda100", "repair": "#d1495b"}
POLICY_NAMES = {
    "full_ppo": "Full PPO",
    "blind_ppo": "Blind PPO",
    "threshold_spt": "Threshold+SPT",
    "spt": "SPT",
    "lpt": "LPT",
    "fifo": "FIFO",
}


# Risk layer (Kaul): figures from the committed calibration and diagnostic CSVs


def calibration_curves_figure(predictions: dict[str, pd.DataFrame]) -> Figure:
    figure, axes = plt.subplots(2, 2, figsize=(8.4, 6.4), sharey=True)
    for row, detector in enumerate(DETECTORS):
        frame = predictions[detector]
        for col, dataset in enumerate(DATASETS):
            axis, rows = axes[row][col], frame[frame["dataset"] == dataset]
            score = f"{detector}_score"
            axis.scatter(rows[score], rows["rul_true"], s=2, color=MUTED, alpha=0.12, linewidths=0, label="calibration cycles")
            curve = rows.sort_values(score)
            axis.plot(curve[score], curve["rul_estimate"], color=DATASET_COLORS[dataset], linewidth=2, label="isotonic map")
            axis.set_title(f"{detector.upper()} · {dataset}")
            axis.set_xlabel("anomaly score (higher = more anomalous)")
            quiet(axis, "both")
        axes[row][0].set_ylabel("RUL (cycles)")
    axes[0][0].legend(loc="upper right", fontsize=8, markerscale=4)
    figure.tight_layout()
    return figure


def risk_vs_rul_figure(predictions: pd.DataFrame) -> Figure:
    figure, axes = plt.subplots(1, 2, figsize=(8.4, 3.4), sharey=True)
    for axis, dataset in zip(axes, DATASETS, strict=True):
        rows = predictions[predictions["dataset"] == dataset]
        axis.scatter(rows["rul_true"], rows["risk_score"], s=2, color=MUTED, alpha=0.15, linewidths=0)
        binned = rows.groupby(rows["rul_true"] // 10 * 10)["risk_score"].median()
        axis.plot(binned.index, binned.values, color=DATASET_COLORS[dataset], linewidth=2, label="median per 10 cycles")
        axis.invert_xaxis()
        axis.set_ylim(0, 1.02)
        axis.set_title(f"{dataset} calibration engines (OC-SVM, A_ds_iso)")
        axis.set_xlabel("true RUL (cycles, failure at right)")
        quiet(axis, "both")
    axes[0].set_ylabel("risk score")
    axes[0].legend(loc="upper left", fontsize=8)
    figure.tight_layout()
    return figure


def life_fraction(rows: pd.DataFrame) -> np.ndarray:
    return (rows["cycle"].to_numpy() - 1) / max(1, len(rows) - 1)


def risk_trajectories_figure(predictions: pd.DataFrame) -> Figure:
    figure, axes = plt.subplots(1, 2, figsize=(8.4, 3.4), sharey=True)
    grid = np.linspace(0, 1, 101)
    for axis, dataset in zip(axes, DATASETS, strict=True):
        curves = []
        for _, rows in predictions[predictions["dataset"] == dataset].groupby("engine_id"):
            rows = rows.sort_values("cycle")
            axis.plot(life_fraction(rows), rows["risk_score"], color=DATASET_COLORS[dataset], linewidth=0.6, alpha=0.3)
            curves.append(np.interp(grid, life_fraction(rows), rows["risk_score"]))
        axis.plot(grid, np.median(curves, axis=0), color=INK, linewidth=2, label="median engine")
        axis.set_title(f"{dataset}: {len(curves)} calibration engines")
        axis.set_xlabel("fraction of engine life")
        axis.set_ylim(0, 1.02)
        quiet(axis, "both")
    axes[0].set_ylabel("risk score")
    axes[0].legend(loc="lower right", fontsize=8)
    figure.tight_layout()
    return figure


def load_rul_error_bins(experiments: Path) -> pd.DataFrame:
    frames = [
        pd.read_csv(experiments / f"rul_errors_by_bin_{config}_{dataset}_{detector}.csv")
        for config in CAL_CONFIGS
        for dataset in DATASETS
        for detector in DETECTORS
    ]
    return pd.concat(frames, ignore_index=True)


def rul_error_bins_figure(errors: pd.DataFrame) -> Figure:
    figure, axes = plt.subplots(2, 2, figsize=(8.4, 6.0), sharey="row")
    width = 0.8 / len(CAL_CONFIGS)
    positions = np.arange(len(RUL_BINS))
    for row, detector in enumerate(DETECTORS):
        for col, dataset in enumerate(DATASETS):
            axis = axes[row][col]
            for index, config in enumerate(CAL_CONFIGS):
                rows = errors[(errors["model"] == detector) & (errors["dataset"] == dataset) & (errors["config"] == config)]
                mae = rows.set_index("rul_bin").reindex(RUL_BINS)["mae"]
                axis.bar(positions + (index - 2) * width, mae, width, color=CONFIG_COLORS[config], label=config)
            axis.set_xticks(positions, RUL_BINS)
            axis.set_title(f"{detector.upper()} · {dataset}")
            axis.set_xlabel("true RUL bin (cycles)")
            quiet(axis)
        axes[row][0].set_ylabel("RUL MAE (cycles)")
    handles, names = axes[0][0].get_legend_handles_labels()
    figure.tight_layout()
    figure.legend(handles, names, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=len(names), fontsize=8)
    return figure


def anomaly_scores_figure(fit_scores: pd.DataFrame) -> Figure:
    figure, axes = plt.subplots(1, 2, figsize=(8.4, 3.4))
    for axis, detector in zip(axes, DETECTORS, strict=True):
        for dataset in DATASETS:
            rows = fit_scores[fit_scores["dataset"] == dataset]
            by_rul = rows.groupby(rows["rul"].clip(upper=300) // 10 * 10)[f"{detector}_score"]
            low, mid, high = by_rul.quantile(0.25), by_rul.median(), by_rul.quantile(0.75)
            axis.fill_between(mid.index, low, high, color=DATASET_COLORS[dataset], alpha=0.2, linewidth=0)
            axis.plot(mid.index, mid, color=DATASET_COLORS[dataset], linewidth=2, label=dataset)
        axis.invert_xaxis()
        axis.set_title(f"{detector.upper()} (phase 1 detector, 120 fit engines)")
        axis.set_xlabel("true RUL (cycles, capped at 300)")
        axis.set_ylabel("anomaly score: median and IQR")
        quiet(axis, "both")
    axes[0].legend(loc="upper left", fontsize=8)
    figure.tight_layout()
    return figure


def feature_ranking_figure(ranking: pd.DataFrame, top: int = 15) -> Figure:
    rows = ranking[ranking["feat_type"] == "raw"].nsmallest(top, "rank").iloc[::-1]
    figure, axis = plt.subplots(figsize=(4.6, 4.2))
    axis.barh(rows["feature"], rows["composite"], color="#2a78d6")
    axis.set_xlabel("composite score (Spearman ρ and Cohen's d, fit split)")
    axis.set_title(f"top {top} raw sensors")
    quiet(axis, "x")
    figure.tight_layout()
    return figure


def health_models_figure(cmapss: pd.DataFrame, engines: int = 40) -> Figure:
    """The synthetic engine trained and tested PPO; the C-MAPSS one drives the demo baselines."""
    figure, axes = plt.subplots(1, 2, figsize=(8.4, 3.4), sharey=True)
    rng = np.random.default_rng(0)
    for _ in range(engines):
        trajectory = synthetic.sample_engine("test", rng)
        axes[0].plot(np.linspace(0, 1, len(trajectory.risk)), trajectory.risk, color="#898781", linewidth=0.6, alpha=0.4)
    axes[0].set_title(f"synthetic engine ({engines} draws)")
    for _, rows in cmapss.groupby("engine_id"):
        rows = rows.sort_values("cycle")
        axes[1].plot(life_fraction(rows), rows["risk_score"], color=DATASET_COLORS[rows["dataset"].iloc[0]], linewidth=0.6, alpha=0.4)
    axes[1].set_title("C-MAPSS calibration engines (OC-SVM, A_ds_iso)")
    for axis in axes:
        axis.set_xlabel("fraction of engine life")
        axis.set_ylim(0, 1.02)
        quiet(axis, "both")
    axes[0].set_ylabel("observable risk")
    figure.tight_layout()
    return figure


# Schedules from event logs


def schedule_intervals(events: Sequence[dict[str, Any]]) -> list[tuple[int, float, float, str]]:
    """(machine, start, end, kind) for operations, interrupted operations, maintenance and repair.

    A schema-filtered log has no ``repair_end``; there the machine's next risk
    update marks the end of its repair.
    """
    closes_on_risk = not any(event["type"] == "repair_end" for event in events)
    running: dict[int, float] = {}
    offline: dict[int, tuple[float, str]] = {}
    intervals = []
    for event in events:
        t, kind, machine = event["t"], event["type"], event.get("machine")
        if kind == "op_start":
            running[machine] = t
        elif kind == "op_end":
            intervals.append((machine, running.pop(machine), t, "op"))
        elif kind == "breakdown":
            intervals.append((machine, running.pop(machine), t, "lost"))
            offline[machine] = (t, "repair")
        elif kind == "maintenance_start":
            offline[machine] = (t, "maintenance")
        elif kind in ("maintenance_end", "repair_end") or (
            kind == "risk_update" and closes_on_risk and offline.get(machine, (0, ""))[1] == "repair" and t > offline[machine][0]
        ):
            start, downtime = offline.pop(machine)
            intervals.append((machine, start, t, downtime))
    return intervals


def makespan(events: Sequence[dict[str, Any]]) -> float:
    return max(event["t"] for event in events if event["type"] == "episode_end")


def draw_schedule(axis: Axes, log: dict[str, Any], horizon: float) -> None:
    for machine, start, end, kind in schedule_intervals(log["events"]):
        hatch = "////" if kind == "lost" else None
        axis.broken_barh([(start, end - start)], (machine - 0.4, 0.8), facecolors=SCHEDULE_COLORS[kind], edgecolor="white" if kind == "op" else "none", linewidth=0.3, hatch=hatch)
    end = makespan(log["events"])
    axis.axvline(end, color=INK, linewidth=1)
    axis.annotate(f"makespan {end:g}", (end, log["meta"]["n_machines"] - 0.5), xytext=(4, 0), textcoords="offset points", fontsize=8, va="top")
    axis.set_xlim(0, horizon * 1.08)
    axis.set_ylim(-0.6, log["meta"]["n_machines"] - 0.4)
    axis.invert_yaxis()
    axis.set_ylabel("machine")
    axis.spines[["top", "right"]].set_visible(False)


def schedules_figure(logs: Sequence[dict[str, Any]], title: str) -> Figure:
    horizon = max(makespan(log["events"]) for log in logs)
    figure, axes = plt.subplots(len(logs), 1, figsize=(8.4, 2.1 * len(logs)), sharex=True, squeeze=False)
    for axis, log in zip(axes[:, 0], logs, strict=True):
        draw_schedule(axis, log, horizon)
        tau = f" (τ={log['meta']['tau']:g})" if log["meta"].get("tau") is not None else ""
        axis.set_title(f"{POLICY_NAMES[log['meta']['policy']]}{tau}", color=COLORS[log["meta"]["policy"]])
    axes[-1, 0].set_xlabel("time")
    legend = [plt.Rectangle((0, 0), 1, 1, facecolor=color, hatch="////" if kind == "lost" else None) for kind, color in SCHEDULE_COLORS.items()]
    figure.suptitle(title, x=0.01, ha="left", fontsize=9, color=MUTED)
    figure.tight_layout()
    figure.legend(legend, ["operation", "interrupted (lost work)", "preventive maintenance", "repair"], loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=4, fontsize=8)
    return figure


def risk_heatmap_figure(log: dict[str, Any], title: str) -> Figure:
    end = int(makespan(log["events"]))
    machines = log["meta"]["n_machines"]
    risk = np.full((machines, end + 1), np.nan)
    for event in log["events"]:
        if event["type"] == "risk_update":
            risk[event["machine"], int(event["t"]) :] = event["risk"]
    figure, axis = plt.subplots(figsize=(8.4, 3.2))
    image = axis.imshow(risk, aspect="auto", cmap="YlOrRd", vmin=0, vmax=1, interpolation="nearest", extent=(0, end, machines - 0.5, -0.5))
    for event in log["events"]:
        if event["type"] in ("maintenance_start", "breakdown"):
            marker, color = ("|", "#2a78d6") if event["type"] == "maintenance_start" else ("x", INK)
            axis.plot(event["t"], event["machine"], marker=marker, color=color, markersize=6, linestyle="none")
    axis.set_xlabel("time")
    axis.set_ylabel("machine")
    axis.set_yticks(range(0, machines, 2))
    axis.set_title(title)
    figure.colorbar(image, ax=axis, label="observed risk", pad=0.01)
    axis.plot([], [], "|", color="#2a78d6", label="maintenance")
    axis.plot([], [], "x", color=INK, label="breakdown")
    axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, fontsize=8)
    figure.tight_layout()
    return figure


# Real-health-model baselines (results/demo)


def baselines_figure(summary: pd.DataFrame, metric: str, label: str) -> Figure:
    instances = list(dict.fromkeys(summary["instance"]))
    policies = list(dict.fromkeys(summary["policy"]))
    regimes = list(dict.fromkeys(summary["regime"]))
    figure, axes = plt.subplots(1, len(instances), figsize=(2.9 * len(instances), 3.2), sharey=False)
    width = 0.8 / len(policies)
    for axis, instance in zip(np.atleast_1d(axes), instances, strict=True):
        rows = summary[summary["instance"] == instance]
        for index, policy in enumerate(policies):
            values = rows[rows["policy"] == policy].set_index("regime").reindex(regimes)
            error = values.get(metric.replace("_mean", "_std"))
            axis.bar(np.arange(len(regimes)) + (index - (len(policies) - 1) / 2) * width, values[metric], width, yerr=error, color=COLORS[policy], label=POLICY_NAMES[policy], error_kw={"elinewidth": 0.8, "ecolor": MUTED})
        axis.set_xticks(np.arange(len(regimes)), regimes)
        axis.set_title(f"{instance} ({rows['size'].iloc[0]})")
        axis.set_xlabel("failure regime")
        quiet(axis)
    np.atleast_1d(axes)[0].set_ylabel(label)
    handles, names = np.atleast_1d(axes)[0].get_legend_handles_labels()
    figure.tight_layout()
    figure.legend(handles, names, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=len(names), fontsize=8)
    return figure


# Tables


def latex_table(frame: pd.DataFrame, caption: str, label: str) -> str:
    """A booktabs table. Values are written as given, so format them first."""
    columns = "l" * frame.shape[1]
    header = " & ".join(str(c).replace("_", r"\_") for c in frame.columns) + r" \\"
    rows = [" & ".join(str(v).replace("_", r"\_") for v in row) + r" \\" for row in frame.itertuples(index=False)]
    return "\n".join(
        [
            r"\begin{table}[t]",
            r"\centering",
            rf"\caption{{{caption}}}",
            rf"\label{{{label}}}",
            r"\small",
            rf"\begin{{tabular}}{{{columns}}}",
            r"\toprule",
            header,
            r"\midrule",
            *rows,
            r"\bottomrule",
            r"\end{tabular}",
            r"\end{table}",
            "",
        ]
    )


def interval(mean: float, low: float, high: float, digits: int = 3) -> str:
    return f"{mean:.{digits}f} [{low:.{digits}f}, {high:.{digits}f}]"


def final_summary_table(summary: pd.DataFrame) -> pd.DataFrame:
    rows = summary[summary["size"] == "all"]
    return pd.DataFrame(
        {
            "regime": rows["regime"],
            "policy": rows["policy"].map(POLICY_NAMES),
            "gap": [interval(r.gap_mean, r.gap_lo, r.gap_hi) for r in rows.itertuples()],
            "breakdowns/100 ops": [interval(r.breakdown_rate_mean, r.breakdown_rate_lo, r.breakdown_rate_hi, 2) for r in rows.itertuples()],
            "maint. share": [interval(r.maintenance_share_mean, r.maintenance_share_lo, r.maintenance_share_hi) for r in rows.itertuples()],
        }
    )


def final_paired_table(paired: pd.DataFrame) -> pd.DataFrame:
    rows = paired[paired["metric"] == "gap"]
    return pd.DataFrame(
        {
            "comparison": rows["a"].map(POLICY_NAMES) + " − " + rows["b"].map(POLICY_NAMES),
            "regime": rows["regime"],
            "mean gap difference [95% CI]": [interval(r.mean_difference, r.lo, r.hi) for r in rows.itertuples()],
            "a lower (share of pairs)": rows["a_lower"].map("{:.2f}".format),
            "Holm p": rows["holm_p"].map("{:.2g}".format),
        }
    )


def baselines_table(summary: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "instance": summary["instance"],
            "regime": summary["regime"],
            "policy": summary["policy"].map(POLICY_NAMES),
            "tau": summary["tau"].map(lambda tau: "" if pd.isna(tau) else f"{tau:g}"),
            "makespan (mean ± sd)": [f"{r.makespan_mean:.0f} ± {r.makespan_std:.0f}" for r in summary.itertuples()],
            "breakdowns": summary["breakdowns_mean"].map("{:.1f}".format),
            "maintenances": summary["maintenances_mean"].map("{:.1f}".format),
        }
    )


def near_failure_table(errors: pd.DataFrame) -> pd.DataFrame:
    rows = errors[errors["rul_bin"] == RUL_BINS[0]]
    table = rows.pivot_table(index="config", columns=["model", "dataset"], values="mae").reindex(CAL_CONFIGS)
    table.columns = [f"{model.upper()} {dataset}" for model, dataset in table.columns]
    return table.map("{:.1f}".format).reset_index()


# Assembly


def copy(sources: Iterable[Path], target: Path) -> None:
    target.mkdir(parents=True, exist_ok=True)
    for source in sources:
        shutil.copy2(source, target / source.name)


def write_table(frame: pd.DataFrame, path: Path, caption: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path.with_suffix(".csv"), index=False)
    path.with_suffix(".tex").write_text(latex_table(frame, caption, f"tab:{path.stem}"), encoding="utf-8")


def read_log(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def risk_model(out: Path, written: list[Path]) -> None:
    out = out / "01_risk_model"
    predictions = {detector: pd.read_csv(predictions_path(detector)) for detector in DETECTORS}
    errors = load_rul_error_bins(RESULTS / "calibration_experiments")
    save(calibration_curves_figure(predictions), out / "calibration_curves.png", written)
    save(risk_vs_rul_figure(predictions["ocsvm"]), out / "risk_vs_true_rul.png", written)
    save(risk_trajectories_figure(predictions["ocsvm"]), out / "risk_trajectories.png", written)
    save(rul_error_bins_figure(errors), out / "rul_mae_by_bin.png", written)
    save(anomaly_scores_figure(pd.read_csv(RESULTS / "all_fit_scores.csv")), out / "anomaly_score_vs_rul.png", written)
    save(feature_ranking_figure(pd.read_csv(RESULTS / "feature_analysis" / "feature_ranking_combined.csv")), out / "feature_ranking.png", written)
    save(health_models_figure(predictions["ocsvm"]), out / "health_models_compared.png", written)
    write_table(near_failure_table(errors), out / "tables" / "near_failure_mae", "Near-failure RUL MAE (cycles, true RUL 0--20) on the 40 calibration engines.")
    copy(
        [
            RESULTS / "calibration_experiments" / "summary_all_experiments.csv",
            RESULTS / "anomaly_experiments" / "summary_all_configs.csv",
            RESULTS / "summary_separation_overall.csv",
            RESULTS / "summary_spearman_overall.csv",
            RESULTS / "summary_early_warning_overall.csv",
        ],
        out / "tables",
    )
    copy(
        [
            RESULTS / "diagnostic_report.md",
            RESULTS / "anomaly_experiments" / "phase2_anomaly_experiments.md",
            RESULTS / "calibration_experiments" / "phase3_calibration_results.md",
            RESULTS / "feature_analysis" / "feature_analysis_report.md",
            RESULTS / "finalisation" / "next_steps_and_architecture.md",
        ],
        out / "reports",
    )
    engines = cmapss_engines()
    split = pd.DataFrame([{"engine_id": e.engine_id, "dataset": e.dataset, "cycles": len(e.trajectory.risk)} for e in engines.engines("calibration")])
    split.to_csv(out / "tables" / "calibration_engines.csv", index=False)


def cmapss_baselines(out: Path, written: list[Path]) -> None:
    source, out = RESULTS / "demo", out / "02_cmapss_baselines"
    summary = pd.read_csv(source / "summary.csv")
    save(baselines_figure(summary, "makespan_mean", "makespan (mean ± sd over 10 seeds)"), out / "makespan.png", written)
    save(baselines_figure(summary, "breakdowns_mean", "breakdowns per episode"), out / "breakdowns.png", written)
    save(baselines_figure(summary, "maintenances_mean", "maintenances per episode"), out / "maintenances.png", written)
    logs = {log["meta"]["policy"]: log for log in map(read_log, sorted((source / "logs").glob("*.json")))}
    order = [logs[p] for p in ("threshold_spt", "spt", "fifo", "lpt") if p in logs]
    meta = order[0]["meta"]
    title = f"{meta['instance']}, {meta['regime']} regime, seed {meta['seed']}, C-MAPSS health model"
    save(schedules_figure(order, title), out / f"schedules_{meta['instance']}_{meta['regime']}.png", written)
    save(risk_heatmap_figure(logs["threshold_spt"], f"Threshold+SPT · {title}"), out / f"risk_{meta['instance']}_{meta['regime']}_threshold_spt.png", written)
    write_table(baselines_table(summary), out / "tables" / "baselines", "Baselines on the C-MAPSS health model (10 seeds per cell).")
    copy([source / "summary.csv", source / "episodes.csv", source / "tau_selection.csv"], out / "tables")
    copy(sorted((source / "logs").glob("*.json")), out / "logs")


def protocol_run(out: Path, protocol_path: Path, name: str, written: list[Path], *, schedule_instance: str | None) -> None:
    protocol = load_protocol(protocol_path)
    source, out = RESULTS / protocol.short_hash, out / name
    copy(sorted((source / "figures").glob("*.png")) + sorted((source / "figures").glob("*.pdf")), out / "figures")
    tables = [source / f for f in ("summary.csv", "paired.csv", "paired_holm.csv", "reference.csv", "selection.json")]
    copy([t for t in tables if t.exists()], out / "tables")
    copy([source / "report.md"], out)
    if schedule_instance is None:
        return
    summary, paired = pd.read_csv(source / "summary.csv"), pd.read_csv(source / "paired_holm.csv")
    write_table(final_summary_table(summary), out / "tables" / "test_summary", "Test results over 15 Taillard instances x 10 seeds: mean and 95% bootstrap CI over instances.")
    write_table(final_paired_table(paired), out / "tables" / "paired_gap", "Paired gap differences (a - b); Wilcoxon signed-rank over instances, Holm-adjusted.")
    for regime in protocol.regime_names:
        paths = {p.stem.split("s2000_")[1]: p for p in (source / "logs").glob(f"{schedule_instance}_{regime}_s2000_*.json")}
        chosen = [next(p for k, p in paths.items() if k.startswith(prefix)) for prefix in ("threshold_spt", "full_ppo_s0", "blind_ppo_s0", "spt")]
        logs = [read_log(path) for path in chosen]
        for log, path in zip(logs, chosen, strict=True):
            if log["meta"]["policy"] == "threshold_spt":
                log["meta"]["tau"] = float(path.stem.split("tau=")[1])
        title = f"{schedule_instance}, {regime} regime, seed 2000, synthetic health model (PPO: training seed 0)"
        save(schedules_figure(logs, title), out / "schedules" / f"schedules_{schedule_instance}_{regime}.png", written)
        save(risk_heatmap_figure(logs[1], f"Full PPO · {title}"), out / "schedules" / f"risk_{schedule_instance}_{regime}_full_ppo.png", written)
    copy([protocol_path, REPO_ROOT / "shared" / "schemas" / "event_log.schema.json"], out / "protocol")
    (out / "protocol" / "sha256.txt").write_text(f"{protocol_path.name} {protocol.sha256}\n", encoding="utf-8")


def build(out: Path) -> list[Path]:
    written: list[Path] = []
    risk_model(out, written)
    cmapss_baselines(out, written)
    protocol_run(out, FINAL_PROTOCOL, "03_final_run", written, schedule_instance="ta06")
    protocol_run(out, PILOT_PROTOCOL, "04_pilot_run", written, schedule_instance=None)
    return written


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Collect report and paper evidence into one folder.")
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "evidences")
    args = parser.parse_args(argv)
    written = build(args.out)
    print(f"drew {len(written)} figures (PNG + PDF) under {args.out}")


if __name__ == "__main__":
    main()
