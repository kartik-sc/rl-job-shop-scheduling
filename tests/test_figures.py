"""The report generator and status command work on whatever a run has saved so far."""

from pathlib import Path

import numpy as np
import pandas as pd

from backend.evaluation.figures import draw_all, holm, markdown_table
from backend.training.protocol import load_protocol
from backend.training.status import protocol_status, run_status

SMOKE = Path("configs/smoke.toml")


def test_holm_matches_hand_computed_values() -> None:
    adjusted = holm(pd.Series([0.01, 0.04, np.nan, 0.03]))
    assert np.allclose(adjusted.dropna().to_numpy(), [0.03, 0.06, 0.06])
    assert np.isnan(adjusted.iloc[2])


def test_markdown_table_blanks_missing_values() -> None:
    table = markdown_table(pd.DataFrame({"policy": ["spt"], "gap": [np.nan]}))
    assert table.splitlines()[-1] == "| spt |  |"


def test_report_is_written_before_any_run_exists(tmp_path: Path) -> None:
    report = draw_all(load_protocol(SMOKE), tmp_path / "runs", tmp_path / "results")
    assert report.exists() and not (report.parent / "figures").exists()


def test_status_reads_a_partial_progress_file(tmp_path: Path) -> None:
    run = tmp_path / "full_high_s0"
    run.mkdir()
    pd.DataFrame(
        {"time/total_timesteps": [1000, 2000], "time/fps": [500.0, 500.0], "rollout/ep_rew_mean": [-20.0, -19.0]}
    ).to_csv(run / "progress.csv", index=False)
    status = run_status(run, budget=10_000)
    assert (status.state, status.steps, status.remaining_seconds) == ("running", 2000, 16.0)


def test_status_lists_every_run_of_the_protocol(tmp_path: Path) -> None:
    protocol = load_protocol(SMOKE)
    statuses = protocol_status(protocol, tmp_path)
    assert len(statuses) == 2 * len(protocol.regime_names) * len(protocol.seeds.train)
    assert {status.state for status in statuses} == {"queued"}
