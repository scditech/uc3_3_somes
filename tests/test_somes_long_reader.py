"""somes_long reader (DD-23) and the local output mode of onedata_io."""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pieces.common_somes.somes_long import (
    load_frame_from_somes_long,
    read_load_frame,
    resolve_somes_long_file,
)


def _somes_long(start_utc: str = "2026-10-14 20:00", periods: int = 16) -> pd.DataFrame:
    t = pd.date_range(start_utc, periods=periods, freq="15min", tz="UTC")
    rows = []
    for sid, qty, val in (("areal", "load_kw", 3.0), ("tepelne_cerpadlo", "load_kw", 1.0),
                          ("ostatna_spotreba", "load_kw", 2.0), ("mono", "pv_kw_measured", 5.0)):
        for i, ts in enumerate(t):
            v, flag = val, "ok"
            if sid == "ostatna_spotreba" and i == 3:
                v, flag = np.nan, "missing"
            rows.append({"datetime": ts, "source_id": "umms_merged", "series_id": sid, "quantity": qty,
                         "value": v, "quality_flag": flag})
    return pd.DataFrame(rows)


def _dataset(tmp_path: Path, df: pd.DataFrame) -> Path:
    d = tmp_path / "UMMS_SAV_ref_test"
    d.mkdir()
    df.to_parquet(d / "somes_long.parquet", index=False)
    (d / "manifest.json").write_text(json.dumps({"dataset": "UMMS_SAV_ref_test", "version": "test"}), encoding="utf-8")
    return d


def test_load_frame_consumers_local_time_and_missing():
    frame, rep = load_frame_from_somes_long(_somes_long())
    assert rep["series_used"] == ["ostatna_spotreba", "tepelne_cerpadlo"]  # areal (site total) and PV excluded
    assert list(frame.columns) == ["datetime", "department_id", "load_kw"]
    # 2026-10-14 20:00 UTC = 22:00 CEST, naive local time
    assert frame["datetime"].min() == pd.Timestamp("2026-10-14 22:00")
    assert rep["rows_without_value_dropped"] == 1 and len(frame) == 31  # never filled with 0 kW
    assert frame.loc[frame.department_id == "tepelne_cerpadlo", "load_kw"].eq(1.0).all()
    # explicit consumers; unknown consumer -> error
    frame, rep = load_frame_from_somes_long(_somes_long(), consumers=["areal"])
    assert rep["series_used"] == ["areal"]
    with pytest.raises(ValueError, match="not in the dataset"):
        load_frame_from_somes_long(_somes_long(), consumers=["kompresor"])


def test_dst_autumn_repeated_hour_kept_once():
    # 2026-10-25: 00:00-01:45 UTC = 02:00-02:45 CEST and 02:00-02:45 CET (same local labels)
    frame, rep = load_frame_from_somes_long(_somes_long("2026-10-25 00:00", 8), consumers=["tepelne_cerpadlo"])
    assert rep["dst_repeated_hour_dropped"] == 4 and frame["datetime"].is_unique


def test_resolve_dataset_folder_and_file(tmp_path: Path):
    d = _dataset(tmp_path, _somes_long())
    assert resolve_somes_long_file(d) == d / "somes_long.parquet"
    assert resolve_somes_long_file(d / "somes_long.parquet") == d / "somes_long.parquet"
    legacy = tmp_path / "load.csv"
    pd.DataFrame({"datetime": ["2026-10-14 00:00:00"], "department_id": ["a"], "load_kw": [1.0]}).to_csv(legacy, index=False)
    assert resolve_somes_long_file(legacy) is None and read_load_frame(legacy) is None
    frame, rep = read_load_frame(d)
    assert rep["dataset"] == "UMMS_SAV_ref_test" and len(frame) == 31


def test_fetch_energy_reads_somes_long_dataset(tmp_path: Path):
    from pieces.FetchEnergyDataPiece.models import InputModel
    from pieces.FetchEnergyDataPiece.piece import FetchEnergyDataPiece

    d = _dataset(tmp_path, _somes_long())
    prices = tmp_path / "prices.csv"
    pd.DataFrame({"datetime": pd.date_range("2026-10-14 22:00", periods=16, freq="15min"),
                  "price_eur_kwh": 0.1}).to_csv(prices, index=False)
    out = tmp_path / "out"
    out.mkdir()
    piece = FetchEnergyDataPiece()
    piece.results_path = str(out)
    piece.piece_function(InputModel(load_csv=str(d), prices_csv=str(prices)), None)
    merged = pd.read_parquet(out / "merged_energy_data.parquet")
    assert set(merged.department_id) == {"tepelne_cerpadlo", "ostatna_spotreba"}
    assert merged["price_eur_kwh"].eq(0.1).all() and len(merged) == 31
    rep = json.loads((out / "somes_long_adapter_report.json").read_text(encoding="utf-8"))
    assert rep["dataset"] == "UMMS_SAV_ref_test"


def test_plan_day_from_somes_long_dataset(tmp_path: Path):
    from pieces.OpenMeteoPVDataPiece.piece import _last_reading, _resolve_plan_day

    d = _dataset(tmp_path, _somes_long())  # last UTC 2026-10-14 23:45 = 15.10. 01:45 local
    assert _last_reading(str(d)) == datetime(2026, 10, 15, 1, 45)
    day, src, last = _resolve_plan_day("", str(d), None, "2026-01-07")
    assert day.isoformat() == "2026-10-16" and last == datetime(2026, 10, 15, 1, 45)


def test_outputs_local_mode_disables_onedata_writes(monkeypatch, tmp_path: Path):
    from pieces.common import onedata_io as od

    for val in ("local", "None", "off", "-"):
        assert od.outputs_local({"onedata_output_dir": val}) is True
        assert od._output_base({"onedata_output_dir": val}) is None
    assert od.outputs_local({"onedata_output_dir": "onedata:///SCDI/UC3.3_SOMES/outputs"}) is False
    (tmp_path / "a.csv").write_text("x\n1\n", encoding="utf-8")
    # no mirror even with a token configured
    monkeypatch.setattr(od, "_onedata_configured", True, raising=False)
    assert od.mirror_results(tmp_path, {"onedata_output_dir": "local"}, "P", run_id="r1") is None


def test_all_pieces_compile():
    """Every piece module must at least compile (catches broken edits before a Domino run)."""
    import py_compile

    root = Path(__file__).resolve().parents[1] / "pieces"
    for f in root.rglob("*.py"):
        py_compile.compile(str(f), doraise=True)


def test_only_site_total_is_not_used_as_consumer():
    """PR #4 review: excluded site totals are never re-included silently."""
    df = _somes_long()
    only_total = df[df.series_id.isin(["areal", "mono"])]
    with pytest.raises(ValueError, match="no consumer load series"):
        load_frame_from_somes_long(only_total)
    frame, rep = load_frame_from_somes_long(only_total, consumers=["areal"])  # explicit opt-in
    assert rep["series_used"] == ["areal"] and len(frame) == 16


def test_plan_day_uses_the_resolved_site_timezone(tmp_path: Path):
    """PR #4 review: planning day and forecast in one timezone (site_timezone of node 200)."""
    from pieces.OpenMeteoPVDataPiece.piece import _resolve_plan_day

    d = _dataset(tmp_path, _somes_long())  # last reading 2026-10-14 23:45 UTC
    assert _resolve_plan_day("", str(d), None, "2026-01-07", site_timezone="UTC")[2] == datetime(2026, 10, 14, 23, 45)
    assert _resolve_plan_day("", str(d), None, "2026-01-07", site_timezone="Europe/Bratislava")[2] == datetime(2026, 10, 15, 1, 45)
