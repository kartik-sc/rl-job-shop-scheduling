"""Progress of every training run of a protocol, with an ETA.

    python -m backend.training.status --protocol configs/protocol.toml [--runs runs]
    watch -n 60 python -m backend.training.status --protocol configs/protocol.toml
"""

import argparse
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from backend.training.protocol import MODES, Protocol, load_protocol
from backend.training.train import run_dir


@dataclass(frozen=True, slots=True)
class RunStatus:
    name: str
    state: str
    steps: int
    budget: int
    fps: float
    reward: float

    @property
    def share(self) -> float:
        return self.steps / self.budget if self.budget else 0.0

    @property
    def remaining_seconds(self) -> float:
        return (self.budget - self.steps) / self.fps if self.state == "running" and self.fps else 0.0


def run_status(directory: Path, budget: int) -> RunStatus:
    name = directory.name
    if (directory / "final.zip").exists():
        return RunStatus(name, "done", budget, budget, 0.0, _last_reward(directory))
    progress = directory / "progress.csv"
    if not progress.exists() or progress.stat().st_size == 0:
        return RunStatus(name, "running" if directory.exists() else "queued", 0, budget, 0.0, float("nan"))
    rows = pd.read_csv(progress)
    if rows.empty:
        return RunStatus(name, "running", 0, budget, 0.0, float("nan"))
    last = rows.iloc[-1]
    recent_fps = rows["time/fps"].tail(5).mean()
    return RunStatus(name, "running", int(last["time/total_timesteps"]), budget, float(recent_fps), float(last["rollout/ep_rew_mean"]))


def _last_reward(directory: Path) -> float:
    progress = directory / "progress.csv"
    if not progress.exists():
        return float("nan")
    rows = pd.read_csv(progress)
    return float(rows["rollout/ep_rew_mean"].iloc[-1]) if not rows.empty else float("nan")


def protocol_status(protocol: Protocol, runs_root: Path) -> list[RunStatus]:
    return [
        run_status(run_dir(runs_root, protocol, mode, regime, seed), protocol.budget.steps(mode))
        for regime in protocol.regime_names
        for mode in MODES
        for seed in protocol.seeds.train
    ]


def total_remaining_hours(statuses: Sequence[RunStatus], parallel: int) -> float:
    """Rough: unfinished steps over the current combined speed of the running runs."""
    running = [status for status in statuses if status.state == "running" and status.fps]
    speed = sum(status.fps for status in running) / max(1, len(running)) * parallel
    left = sum(status.budget - status.steps for status in statuses if status.state != "done")
    if not left:
        return 0.0
    return left / speed / 3600 if speed else float("nan")


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Show training progress for a protocol.")
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--parallel", type=int, default=2, help="runs at once, for the overall ETA")
    args = parser.parse_args(argv)

    protocol = load_protocol(args.protocol)
    root = args.runs / protocol.short_hash
    if not root.exists():
        print(f"protocol {protocol.short_hash}: nothing started yet ({root} does not exist).")
        print("Start it with: bash scripts/run_protocol.sh  (it stops at once if the git tree has uncommitted changes)")
        return
    statuses = protocol_status(protocol, args.runs)
    print(f"protocol {protocol.short_hash}  ({root})")
    print(f"{'run':<22}{'state':<9}{'steps':>13}{'%':>7}{'steps/s':>9}{'ETA min':>9}{'reward':>9}")
    for status in statuses:
        eta = f"{status.remaining_seconds / 60:.0f}" if status.remaining_seconds else ""
        fps = f"{status.fps:.0f}" if status.fps else ""
        reward = "" if status.reward != status.reward else f"{status.reward:.2f}"
        print(
            f"{status.name:<22}{status.state:<9}{status.steps:>13,}{100 * status.share:>6.1f}%"
            f"{fps:>9}{eta:>9}{reward:>9}"
        )
    done = sum(status.state == "done" for status in statuses)
    hours = total_remaining_hours(statuses, args.parallel)
    eta = "ETA after the first rollout" if hours != hours else f"about {hours:.1f} h of training left"
    print(f"{done}/{len(statuses)} runs done; {eta}")
    launcher = args.runs / protocol.short_hash / "launcher" / "status.log"
    if launcher.exists():
        print("\nlast launcher events:")
        print("\n".join(launcher.read_text().splitlines()[-5:]))


if __name__ == "__main__":
    main()
