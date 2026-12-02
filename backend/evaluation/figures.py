"""Every figure and table of a protocol run, redrawn from the files it saved.

    python -m backend.evaluation.figures --protocol configs/protocol.toml [--runs runs] [--results results]

Reads only CSV and JSON, so it can run at any time: training figures use whatever
``progress.csv`` holds so far, and evaluation figures appear once their inputs exist.
Writes, under ``results/<hash>/``:
    figures/training_*.png             PPO curves per regime, every seed, full vs blind
    figures/diagnostics_<regime>.png   every train/* and fps scalar SB3 logged
    figures/selection_tau.png          tuning gap per tau (threshold + SPT)
    figures/selection_checkpoints.png  tuning gap per checkpoint, chosen one ringed
    figures/test_<metric>.png          test mean and 95% CI per policy and regime
    figures/test_by_size.png           test gap per instance size
    figures/test_per_instance.png      test gap per instance
    figures/paired.png                 paired differences with 95% CIs, Holm-adjusted p
    report.md                          every table above, provenance and a figure index
"""

import argparse
import json
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from backend.evaluation.episodes import results_dir
from backend.training.protocol import MODES, Protocol, load_protocol

COLORS = {
    "spt": "#2a78d6",
    "lpt": "#eb6834",
    "fifo": "#1baf7a",
    "threshold_spt": "#eda100",
    "full_ppo": "#e87ba4",
    "blind_ppo": "#008300",
}
POLICIES = ("full_ppo", "blind_ppo", "threshold_spt", "fifo", "spt", "lpt")
REGIME_ORDER = ("low", "medium", "high")
INK, MUTED, GRID, BASELINE, SURFACE = "#0b0b0b", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb"

TRAINING = {
    "rollout/ep_rew_mean": ("reward", "episode reward (−makespan / mean operation)"),
    "episode/breakdowns_per_100_ops": ("breakdowns", "breakdowns per 100 operations"),
    "episode/maintenances_per_100_ops": ("maintenances", "maintenances per 100 operations"),
    "rollout/ep_len_mean": ("episode_length", "decisions per episode"),
}
CONSTANT_SCALARS = ("train/learning_rate", "train/clip_range", "train/n_updates")
TEST_METRICS = {
    "gap": "gap to best-known makespan",
    "breakdown_rate": "breakdowns per 100 operations",
    "maintenance_share": "maintenance downtime / machine time",
}
SMOOTHING = 5

plt.rcParams.update(
    {
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "axes.edgecolor": BASELINE,
        "axes.labelcolor": INK,
        "axes.titlecolor": INK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "xtick.labelcolor": INK,
        "ytick.labelcolor": INK,
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.titlelocation": "left",
        "legend.frameon": False,
    }
)


# Loading


def load_training(runs: Path) -> pd.DataFrame:
    """Every rollout row of every run, with mode, regime, seed and progress as a share of its budget."""
    frames = []
    for config_path in sorted(runs.glob("*/config.json")):
        config = json.loads(config_path.read_text())
        progress = config_path.parent / "progress.csv"
        if not progress.exists() or progress.stat().st_size == 0:
            continue
        rows = pd.read_csv(progress)
        if rows.empty:
            continue
        frames.append(
            rows.assign(
                mode=config["mode"],
                regime=config["regime"],
                seed=config["train_seed"],
                total_steps=config["total_steps"],
                budget_share=rows["time/total_timesteps"] / config["total_steps"],
            )
        )
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def load_json(path: Path) -> dict[str, Any] | None:
    return json.loads(path.read_text()) if path.exists() else None


def load_csv(path: Path) -> pd.DataFrame | None:
    return pd.read_csv(path) if path.exists() else None


def load_test_episodes(out: Path) -> pd.DataFrame | None:
    files = sorted((out / "episodes").glob("*.csv"))
    return pd.concat([pd.read_csv(path) for path in files], ignore_index=True) if files else None


def regimes_in(frame: pd.DataFrame) -> list[str]:
    present = set(frame["regime"])
    return [r for r in REGIME_ORDER if r in present] + sorted(present - set(REGIME_ORDER))


def policies_in(frame: pd.DataFrame) -> list[str]:
    present = set(frame["policy"])
    return [p for p in POLICIES if p in present] + sorted(present - set(POLICIES))


# Statistics


def holm(p_values: pd.Series) -> pd.Series:
    """Holm-Bonferroni adjusted p-values over every non-missing entry."""
    valid = p_values.dropna().sort_values()
    m = len(valid)
    adjusted = np.minimum(1.0, np.maximum.accumulate([(m - i) * p for i, p in enumerate(valid)]))
    return pd.Series(adjusted, index=valid.index).reindex(p_values.index)


def final_training_values(training: pd.DataFrame, last: int = 10) -> pd.DataFrame:
    """Mean of the last ``last`` rollouts of each run, with its progress."""
    columns = [key for key in TRAINING if key in training]
    rows = []
    for (mode, regime, seed), run in training.groupby(["mode", "regime", "seed"]):
        tail = run.sort_values("time/total_timesteps").tail(last)
        row = {"mode": mode, "regime": regime, "seed": seed}
        row["steps"] = int(run["time/total_timesteps"].max())
        row["budget"] = int(run["total_steps"].iloc[0])
        row["minutes"] = round(run["time/time_elapsed"].max() / 60, 1)
        row |= {TRAINING[key][0]: round(tail[key].mean(), 3) for key in columns}
        rows.append(row)
    return pd.DataFrame(rows)


# Drawing


def quiet(axis: Axes, grid: str = "y") -> None:
    axis.spines[["top", "right"]].set_visible(False)
    axis.grid(axis=grid, color=GRID, linewidth=0.8)
    axis.set_axisbelow(True)


def panels(count: int, *, width: float = 4.2, height: float = 3.4, sharey: bool = True) -> tuple[Figure, list[Axes]]:
    figure, axes = plt.subplots(1, count, figsize=(width * count, height), sharey=sharey, squeeze=False)
    return figure, list(axes[0])


def mode_curves(axis: Axes, runs: pd.DataFrame, column: str, *, label_ends: bool = True) -> None:
    """Thin line per training seed, thick line for the mean over seeds, per mode."""
    for mode in MODES:
        rows = runs[(runs["mode"] == mode) & runs[column].notna()]
        if rows.empty:
            continue
        color = COLORS[f"{mode}_ppo"]
        for _, seed_rows in rows.groupby("seed"):
            seed_rows = seed_rows.sort_values("budget_share")
            axis.plot(100 * seed_rows["budget_share"], seed_rows[column], color=color, linewidth=1, alpha=0.3)
        mean = rows.groupby("time/total_timesteps").agg(share=("budget_share", "mean"), value=(column, "mean"))
        smooth = mean["value"].rolling(SMOOTHING, min_periods=1).mean()
        axis.plot(100 * mean["share"], smooth, color=color, linewidth=2, label=f"{mode} PPO")
        if not label_ends:
            continue
        axis.annotate(
            f"{mode} PPO",
            (100 * mean["share"].iloc[-1], smooth.iloc[-1]),
            xytext=(4, 0),
            textcoords="offset points",
            va="center",
            fontsize=8,
            color=INK,
        )


def training_figure(training: pd.DataFrame, column: str, label: str) -> Figure:
    regimes = regimes_in(training)
    figure, axes = panels(len(regimes))
    for axis, regime in zip(axes, regimes, strict=True):
        mode_curves(axis, training[training["regime"] == regime], column)
        axis.set_title(f"{regime} failure regime")
        axis.set_xlabel("training progress (% of the run's step budget)")
        axis.set_xlim(0, 112)
        quiet(axis)
    axes[0].set_ylabel(label)
    handles, names = axes[0].get_legend_handles_labels()
    figure.suptitle(f"thin: one training seed · thick: mean over seeds, {SMOOTHING}-rollout average", x=0.01, ha="left", fontsize=8, color=MUTED)
    figure.tight_layout()
    figure.legend(handles, names, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=len(names), fontsize=8)
    return figure


def diagnostics_figure(runs: pd.DataFrame, regime: str) -> Figure:
    columns = [
        column
        for column in sorted(runs.columns)
        if (column.startswith("train/") and column not in CONSTANT_SCALARS) or column == "time/fps"
    ]
    cols = 4
    rows = -(-len(columns) // cols)
    figure, axes = plt.subplots(rows, cols, figsize=(4 * cols, 2.8 * rows), squeeze=False)
    for axis, column in zip(axes.flat, columns, strict=False):
        mode_curves(axis, runs, column, label_ends=False)
        axis.set_title(column, fontsize=9)
        axis.set_xlim(0, 105)
        quiet(axis)
    for axis in list(axes.flat)[len(columns) :]:
        axis.set_visible(False)
    axes[0][0].legend(fontsize=8)
    figure.suptitle(f"PPO diagnostics, {regime} regime (x: % of budget)", x=0.01, ha="left")
    figure.tight_layout()
    return figure


def selection_tau_figure(selection: dict[str, Any]) -> Figure:
    regimes = [r for r in REGIME_ORDER if r in selection] + sorted(set(selection) - set(REGIME_ORDER))
    figure, axes = panels(len(regimes))
    for axis, regime in zip(axes, regimes, strict=True):
        entry = selection[regime]
        taus = [float(key.removeprefix("tau=")) for key in entry["scores"]]
        gaps = list(entry["scores"].values())
        axis.plot(taus, gaps, color=COLORS["threshold_spt"], linewidth=2, marker="o", markersize=4)
        best = entry["scores"][f"tau={entry['tau']:g}"]
        axis.scatter([entry["tau"]], [best], s=90, facecolors="none", edgecolors=INK, linewidths=1.5, zorder=3)
        axis.annotate(f"chosen τ = {entry['tau']:g}", (entry["tau"], best), xytext=(6, 8), textcoords="offset points", fontsize=8)
        axis.set_title(f"{regime} failure regime")
        axis.set_xlabel("τ (maintain when risk ≥ τ; 1 = never)")
        quiet(axis)
    axes[0].set_ylabel("mean tuning gap (train instances × tune seeds)")
    figure.tight_layout()
    return figure


def checkpoint_step(label: str, trained: int) -> int:
    """``final`` sits at the step training actually stopped, a little past the last checkpoint."""
    return trained if label == "final" else int(label.removeprefix("step_"))


def selection_checkpoint_figure(selection: dict[str, Any], training: pd.DataFrame) -> Figure:
    if training.empty:
        return plt.figure()
    budgets = training.groupby(["mode", "regime"])["total_steps"].first().to_dict()
    trained = training.groupby(["mode", "regime", "seed"])["time/total_timesteps"].max().to_dict()
    regimes = [r for r in REGIME_ORDER if any(r in selection.get(m, {}) for m in MODES)]
    figure, axes = panels(len(regimes))
    for axis, regime in zip(axes, regimes, strict=True):
        for mode in MODES:
            for seed, entry in selection.get(mode, {}).get(regime, {}).items():
                total = budgets[mode, regime]
                stopped = int(trained[mode, regime, int(seed.removeprefix("s"))])
                points = sorted((checkpoint_step(label, stopped) / total * 100, gap) for label, gap in entry["scores"].items())
                xs, ys = zip(*points, strict=True)
                axis.plot(xs, ys, color=COLORS[f"{mode}_ppo"], linewidth=1.5, marker="o", markersize=3, alpha=0.8)
                chosen = checkpoint_step(entry["label"], stopped) / total * 100
                axis.scatter([chosen], [entry["scores"][entry["label"]]], s=80, facecolors="none", edgecolors=INK, linewidths=1.3, zorder=3)
        axis.set_title(f"{regime} failure regime")
        axis.set_xlabel("checkpoint (% of the run's step budget)")
        axis.set_xlim(0, 120)
        quiet(axis)
    axes[0].set_ylabel("mean tuning gap (ringed = chosen)")
    handles = [plt.Line2D([], [], color=COLORS[f"{mode}_ppo"], linewidth=2, label=f"{mode} PPO") for mode in MODES]
    axes[0].legend(handles=handles, fontsize=8)
    figure.tight_layout()
    return figure


def interval_figure(summary: pd.DataFrame, metric: str, label: str) -> Figure:
    """Mean and 95% bootstrap CI over test instances, one row per policy, one panel per regime."""
    rows = summary[summary["size"] == "all"]
    regimes, policies = regimes_in(rows), policies_in(rows)
    figure, axes = panels(len(regimes), height=0.45 * len(policies) + 1.2)
    for axis, regime in zip(axes, regimes, strict=True):
        regime_rows = rows[rows["regime"] == regime].set_index("policy")
        for y, policy in enumerate(policies):
            if policy not in regime_rows.index:
                continue
            row = regime_rows.loc[policy]
            mean, low, high = row[f"{metric}_mean"], row[f"{metric}_lo"], row[f"{metric}_hi"]
            axis.plot([low, high], [y, y], color=COLORS.get(policy, MUTED), linewidth=2)
            axis.scatter([mean], [y], s=36, color=COLORS.get(policy, MUTED), zorder=3)
            axis.annotate(f"{mean:.3f}", (high, y), xytext=(5, 0), textcoords="offset points", va="center", fontsize=8)
        axis.set_yticks(range(len(policies)), [p.replace("_", " ") for p in policies])
        axis.invert_yaxis()
        axis.set_title(f"{regime} failure regime")
        axis.set_xlabel(f"{label} (mean, 95% CI over instances)")
        quiet(axis, grid="x")
    figure.tight_layout()
    return figure


def by_size_figure(summary: pd.DataFrame) -> Figure:
    rows = summary[summary["size"] != "all"]
    regimes, policies, sizes = regimes_in(rows), policies_in(rows), sorted(rows["size"].unique())
    figure, axes = panels(len(regimes))
    width = 0.8 / len(policies)
    for axis, regime in zip(axes, regimes, strict=True):
        regime_rows = rows[rows["regime"] == regime].set_index(["policy", "size"])
        for index, policy in enumerate(policies):
            xs, means, errors = [], [], [[], []]
            for position, size in enumerate(sizes):
                if (policy, size) not in regime_rows.index:
                    continue
                row = regime_rows.loc[(policy, size)]
                xs.append(position + (index - (len(policies) - 1) / 2) * width)
                means.append(row["gap_mean"])
                errors[0].append(row["gap_mean"] - row["gap_lo"])
                errors[1].append(row["gap_hi"] - row["gap_mean"])
            axis.errorbar(xs, means, yerr=errors, fmt="o", color=COLORS.get(policy, MUTED), markersize=6, linewidth=1.5, label=policy.replace("_", " "))
        axis.set_xticks(range(len(sizes)), sizes)
        axis.set_xlabel("instance size (jobs x machines)")
        axis.set_title(f"{regime} failure regime")
        quiet(axis)
    axes[0].set_ylabel("gap to best-known makespan (95% CI)")
    axes[0].legend(fontsize=8)
    figure.tight_layout()
    return figure


def per_instance_figure(episodes: pd.DataFrame) -> Figure:
    means = episodes.groupby(["regime", "policy", "instance"])["gap"].mean().reset_index()
    regimes, policies = regimes_in(means), policies_in(means)
    instances = sorted(means["instance"].unique())
    figure, axes = plt.subplots(len(regimes), 1, figsize=(max(8, 0.6 * len(instances) + 2), 3 * len(regimes)), squeeze=False)
    for axis, regime in zip(axes[:, 0], regimes, strict=True):
        regime_rows = means[means["regime"] == regime]
        for policy in policies:
            rows = regime_rows[regime_rows["policy"] == policy].set_index("instance").reindex(instances)
            axis.plot(range(len(instances)), rows["gap"], marker="o", markersize=5, linewidth=1, color=COLORS.get(policy, MUTED), label=policy.replace("_", " "))
        axis.set_xticks(range(len(instances)), instances, rotation=45)
        axis.set_title(f"{regime} failure regime: gap per test instance (mean over test seeds and training seeds)")
        axis.set_ylabel("gap")
        quiet(axis)
    axes[0, 0].legend(fontsize=8, ncol=len(policies), loc="upper left")
    figure.tight_layout()
    return figure


def paired_figure(paired: pd.DataFrame) -> Figure:
    metrics = [m for m in TEST_METRICS if m in set(paired["metric"])]
    rows_per_metric = paired.groupby("metric").size().max()
    figure, axes = panels(len(metrics), width=4.4, height=0.42 * rows_per_metric + 1.4)
    for axis, metric in zip(axes, metrics, strict=True):
        rows = paired[paired["metric"] == metric].reset_index(drop=True)
        for y, row in rows.iterrows():
            axis.plot([row["lo"], row["hi"]], [y, y], color=INK, linewidth=2)
            axis.scatter([row["mean_difference"]], [y], s=36, color=INK, zorder=3)
            p = row["holm_p"]
            note = "p n/a" if pd.isna(p) else f"p={p:.1g}"
            axis.annotate(note, (row["hi"], y), xytext=(5, 0), textcoords="offset points", va="center", fontsize=7, color=MUTED)
        axis.axvline(0, color=BASELINE, linewidth=1)
        low, high = min(rows["lo"].min(), 0), max(rows["hi"].max(), 0)
        axis.set_xlim(low - 0.05 * (high - low), high + 0.3 * (high - low))
        if axis is axes[0]:
            labels = [f"{a.replace('_', ' ')} − {b.replace('_', ' ')} · {r}" for a, b, r in zip(rows["a"], rows["b"], rows["regime"], strict=True)]
            axis.set_yticks(range(len(rows)), labels, fontsize=7)
            axis.invert_yaxis()
        axis.set_title(TEST_METRICS[metric])
        axis.set_xlabel("a − b (negative = a lower), 95% CI")
        quiet(axis, grid="x")
    figure.suptitle("Paired differences over test instances; Wilcoxon p, Holm-adjusted across every row", x=0.01, ha="left", fontsize=9, color=MUTED)
    figure.tight_layout()
    return figure


# Report


def markdown_table(table: pd.DataFrame, digits: int = 4) -> str:
    def cell(value: Any) -> str:
        if isinstance(value, float):
            return "" if np.isnan(value) else f"{value:.{digits}g}"
        return str(value)

    header = "| " + " | ".join(map(str, table.columns)) + " |"
    rule = "| " + " | ".join("---" for _ in table.columns) + " |"
    body = ["| " + " | ".join(cell(v) for v in row) + " |" for row in table.itertuples(index=False)]
    return "\n".join([header, rule, *body])


def selection_tables(selection: dict[str, Any]) -> Iterator[tuple[str, pd.DataFrame]]:
    if "threshold" in selection:
        taus = [{"regime": r, "tau": e["tau"], "tuning gap": e["scores"][f"tau={e['tau']:g}"], "at grid edge": e["at_grid_edge"]} for r, e in selection["threshold"].items()]
        yield "Threshold + SPT: chosen τ", pd.DataFrame(taus)
    checkpoints = [
        {"mode": mode, "regime": regime, "seed": seed, "chosen": entry["label"], "tuning gap": entry["scores"][entry["label"]], "final gap": entry["scores"].get("final", np.nan)}
        for mode in MODES
        for regime, seeds in selection.get("ppo", {}).get(mode, {}).items()
        for seed, entry in seeds.items()
    ]
    if checkpoints:
        yield "PPO: chosen checkpoint per run", pd.DataFrame(checkpoints)


def write_report(path: Path, protocol: Protocol, sections: list[tuple[str, str]], figures: list[Path]) -> None:
    lines = [
        f"# Protocol {protocol.short_hash} results",
        "",
        f"- protocol: `{protocol.path.as_posix()}` sha256 `{protocol.sha256}`",
        f"- regimes: {', '.join(protocol.regime_names)}; train seeds {list(protocol.seeds.train)}; "
        f"test: {len(protocol.split.test_instances)} instances x {len(protocol.seeds.test)} seeds",
        f"- budgets: blind {protocol.budget.blind_steps:,} steps, full {protocol.budget.full_steps:,} steps",
        "- unit of analysis: the test instance (seeds and training seeds averaged first); "
        "CIs are 95% bootstrap over instances; p-values are Wilcoxon signed-rank over instances, "
        "Holm-adjusted across every row of the paired table.",
        "- regenerate: `python -m backend.evaluation.figures --protocol " + protocol.path.as_posix() + "`",
        "",
    ]
    for title, body in sections:
        lines += [f"## {title}", "", body, ""]
    lines += ["## Figures", ""] + [f"![{figure.stem}](figures/{figure.name})" for figure in figures]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# Pipeline


def save(figure: Figure, path: Path, written: list[Path]) -> None:
    """A 300 dpi PNG for the report and a vector PDF beside it for the paper."""
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=300, bbox_inches="tight")
    figure.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(figure)
    written.append(path)


def draw_all(protocol: Protocol, runs_root: Path, results_root: Path) -> Path:
    out = results_dir(protocol, results_root)
    figures_dir = out / "figures"
    written: list[Path] = []
    sections: list[tuple[str, str]] = []

    training = load_training(runs_root / protocol.short_hash)
    if not training.empty:
        for column, (name, label) in TRAINING.items():
            if column in training:
                save(training_figure(training, column, label), figures_dir / f"training_{name}.png", written)
        for regime in regimes_in(training):
            save(diagnostics_figure(training[training["regime"] == regime], regime), figures_dir / f"diagnostics_{regime}.png", written)
        sections.append(("Training: mean of the last 10 rollouts per run", markdown_table(final_training_values(training))))

    selection = load_json(out / "selection.json")
    if selection:
        if "threshold" in selection:
            save(selection_tau_figure(selection["threshold"]), figures_dir / "selection_tau.png", written)
        if "ppo" in selection:
            save(selection_checkpoint_figure(selection["ppo"], training), figures_dir / "selection_checkpoints.png", written)
        sections += [(title, markdown_table(table)) for title, table in selection_tables(selection)]

    summary = load_csv(out / "summary.csv")
    if summary is not None:
        for metric, label in TEST_METRICS.items():
            save(interval_figure(summary, metric, label), figures_dir / f"test_{metric}.png", written)
        if (summary["size"] != "all").any():
            save(by_size_figure(summary), figures_dir / "test_by_size.png", written)
        sections.append(("Test summary (all sizes)", markdown_table(summary[summary["size"] == "all"].drop(columns="size"))))
        sections.append(("Test summary by instance size", markdown_table(summary[summary["size"] != "all"])))

    episodes = load_test_episodes(out)
    if episodes is not None:
        save(per_instance_figure(episodes), figures_dir / "test_per_instance.png", written)

    paired = load_csv(out / "paired.csv")
    if paired is not None and not paired.empty:
        paired = paired.assign(holm_p=holm(paired["wilcoxon_p"]))
        paired.to_csv(out / "paired_holm.csv", index=False)
        save(paired_figure(paired), figures_dir / "paired.png", written)
        sections.append(("Paired comparisons (a − b; negative = a lower)", markdown_table(paired)))

    out.mkdir(parents=True, exist_ok=True)
    report = out / "report.md"
    write_report(report, protocol, sections, written)
    return report


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Redraw every figure and table of a protocol run.")
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--results", type=Path, default=Path("results"))
    args = parser.parse_args(argv)

    report = draw_all(load_protocol(args.protocol), args.runs, args.results)
    figures = sorted((report.parent / "figures").glob("*.png"))
    print(f"wrote {len(figures)} figures to {report.parent / 'figures'}\nwrote {report}")


if __name__ == "__main__":
    main()
