# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
FLAGGED_PATH = REPO_ROOT / "frontend" / "src" / "data" / "flagged-tasks.json"
FULL_PARQUET = REPO_ROOT / "data" / "full.parquet"
SELECTED_CSV = REPO_ROOT / "data" / "selected_500_instances.csv"


def _load_flagged() -> dict:
    return json.loads(FLAGGED_PATH.read_text(encoding="utf-8"))


def test_flagged_ids_are_unique_and_sorted() -> None:
    ids = _load_flagged()["instanceIds"]
    assert len(ids) == len(set(ids))
    assert ids == sorted(ids)
    assert len(ids) == 139


def test_flagged_ids_exist_in_full_dataset() -> None:
    pq = pytest.importorskip("pyarrow.parquet")
    ids = set(_load_flagged()["instanceIds"])
    table = pq.read_table(FULL_PARQUET, columns=["original_inst_id"])
    present = set(table.column("original_inst_id").to_pylist())
    missing = sorted(ids - present)
    assert missing == []


def test_selected_500_contains_41_verified_and_22_pro_flagged() -> None:
    ids = set(_load_flagged()["instanceIds"])
    with SELECTED_CSV.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    flagged_by_bench = Counter(row["bench"] for row in rows if row["original_inst_id"] in ids)
    assert flagged_by_bench["Verified"] == 41
    assert flagged_by_bench["Pro"] == 22
