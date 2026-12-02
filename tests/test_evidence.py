"""Schedule intervals are read the same from raw and schema-filtered event logs."""

import pandas as pd

from backend.evaluation.evidence import latex_table, schedule_intervals

RAW = [
    {"t": 0, "type": "op_start", "machine": 0, "job": 0, "op": 0},
    {"t": 4, "type": "breakdown", "machine": 0, "job": 0, "op": 0},
    {"t": 5, "type": "risk_update", "machine": 0, "risk": 0.9},
    {"t": 10, "type": "repair_end", "machine": 0},
    {"t": 10, "type": "risk_update", "machine": 0, "risk": 0.1},
    {"t": 10, "type": "op_start", "machine": 0, "job": 0, "op": 0},
    {"t": 16, "type": "op_end", "machine": 0, "job": 0, "op": 0},
    {"t": 16, "type": "maintenance_start", "machine": 0},
    {"t": 18, "type": "maintenance_end", "machine": 0},
    {"t": 18, "type": "episode_end"},
]
EXPECTED = [(0, 0, 4, "lost"), (0, 4, 10, "repair"), (0, 10, 16, "op"), (0, 16, 18, "maintenance")]


def test_raw_log_closes_repairs_on_repair_end() -> None:
    assert schedule_intervals(RAW) == EXPECTED


def test_schema_log_closes_repairs_on_the_next_risk_update() -> None:
    schema = [e for e in RAW if e["type"] != "repair_end" and not (e["type"] == "risk_update" and e["t"] == 5)]
    assert schedule_intervals(schema) == EXPECTED


def test_latex_table_escapes_underscores() -> None:
    table = latex_table(pd.DataFrame({"policy": ["threshold_spt"], "gap": ["0.362"]}), "Gaps.", "tab:gaps")
    assert r"threshold\_spt & 0.362 \\" in table and r"\toprule" in table and r"\label{tab:gaps}" in table
