"""R1 guards for DD-17: planning day (G21) and UTC/local time base of the PV forecast (G30)."""
from __future__ import annotations

from datetime import date
from pathlib import Path

import pandas as pd
import pytest

from pieces.OpenMeteoPVDataPiece.piece import (
    _expected_steps,
    _records_to_local,
    _resolve_plan_day,
    _select_plan_days,
    _site_timezone,
)
from pieces.PvoutToVirtualSolarPiece.piece import PvoutToVirtualSolarPiece

TZ = "Europe/Bratislava"


def _utc_records(start_utc: str, periods: int) -> list[dict]:
    idx = pd.date_range(start_utc, periods=periods, freq="15min")
    return [{"datetime": t.strftime("%Y-%m-%d %H:%M:%S"), "Date": t.strftime("%d.%m.%Y"),
             "Time": t.strftime("%H:%M"), "PVOUT": float(i)} for i, t in enumerate(idx)]


def test_plan_day_is_day_after_last_meter_reading_g21(tmp_path: Path):
    hist = tmp_path / "load.csv"
    pd.DataFrame({"datetime": ["2026-10-14 00:00:00", "2026-10-14 23:45:00"], "load_kw": [1, 2]}).to_csv(hist, index=False)
    day, src = _resolve_plan_day("", str(hist), None, "2026-10-25")
    assert day == date(2026, 10, 15) and src.startswith("plan_day_reference_csv")
    # explicit run parameter wins
    assert _resolve_plan_day("2026-10-20", str(hist), None, "2026-10-25")[0] == date(2026, 10, 20)
    # legacy fallback is still possible but labelled
    day, src = _resolve_plan_day("", "", None, "2026-10-25")
    assert day == date(2026, 10, 26) and "legacy" in src
    with pytest.raises(ValueError, match="ALN-001"):
        _resolve_plan_day("", str(tmp_path / "missing.csv"), None, "2026-10-25")
    with pytest.raises(ValueError, match="ALN-001"):
        _resolve_plan_day("15.10.2026", "", None, "2026-10-25")


def test_forecast_written_in_site_local_time_g30():
    # 2026-10-15 is CEST (UTC+2): 10:00 UTC = 12:00 local
    rec = _records_to_local(_utc_records("2026-10-15 10:00", 1), TZ)[0]
    assert rec["datetime"] == "2026-10-15 12:00:00" and rec["Time"] == "12:00" and rec["Date"] == "15.10.2026"
    # winter (CET, UTC+1)
    rec = _records_to_local(_utc_records("2026-12-15 10:00", 1), TZ)[0]
    assert rec["datetime"] == "2026-12-15 11:00:00"
    assert _site_timezone("", {"site": {"timezone": "Europe/Vienna"}}) == "Europe/Vienna"
    assert _site_timezone("", {}) == TZ


def test_select_plan_days_requires_complete_planning_day():
    # UTC 14.10. 00:00 .. 16.10. 23:45 covers local 15.10. and 16.10. completely
    recs = _records_to_local(_utc_records("2026-10-14 00:00", 3 * 96), TZ)
    kept = _select_plan_days(recs, date(2026, 10, 15), TZ)
    days = sorted({r["datetime"][:10] for r in kept})
    assert days == ["2026-10-15", "2026-10-16"]
    assert sum(r["datetime"][:10] == "2026-10-15" for r in kept) == 96
    # forecast of another period -> stop, no copy of another day
    other = _records_to_local(_utc_records("2026-10-25 00:00", 3 * 96), TZ)
    with pytest.raises(ValueError, match="ALN-001: weather forecast for planning day 2026-10-15"):
        _select_plan_days(other, date(2026, 10, 15), TZ)


def test_dst_days_have_92_and_100_steps():
    assert _expected_steps(date(2026, 3, 29), TZ, 15) == 92
    assert _expected_steps(date(2026, 10, 25), TZ, 15) == 100
    assert _expected_steps(date(2026, 10, 15), TZ, 15) == 96


def _load(path: Path, day: str) -> Path:
    pd.DataFrame({"datetime": pd.date_range(day, periods=96, freq="15min"), "load_kw": 1.0}).to_csv(path, index=False)
    return path


def test_virtual_solar_exact_timestamp_and_night_zero(tmp_path: Path):
    load = _load(tmp_path / "load.csv", "2026-10-15")
    fc = pd.DataFrame({"datetime": pd.date_range("2026-10-15 07:00", periods=40, freq="15min"), "pv_kw": 5.0})
    out, rep = PvoutToVirtualSolarPiece._align_to_load(fc, load, {})
    assert rep["alignment_mode"] == "exact_timestamp" and rep["matched_steps"] == 40
    assert len(out) == 96 and out["pv_kw"].sum() == 200.0
    assert out.set_index("datetime").loc[pd.Timestamp("2026-10-15 06:45"), "pv_kw"] == 0.0


def test_virtual_solar_never_copies_another_day_g21(tmp_path: Path):
    load = _load(tmp_path / "load.csv", "2026-10-15")
    fc = pd.DataFrame({"datetime": pd.date_range("2026-10-26 07:00", periods=40, freq="15min"), "pv_kw": 5.0})
    with pytest.raises(ValueError, match="ALN-001: PV forecast does not cover the planning day"):
        PvoutToVirtualSolarPiece._align_to_load(fc, load, {})
    # same day but on a different time grid -> stop as well
    fc = pd.DataFrame({"datetime": pd.date_range("2026-10-15 07:05", periods=40, freq="15min"), "pv_kw": 5.0})
    with pytest.raises(ValueError, match="no timestamp matches"):
        PvoutToVirtualSolarPiece._align_to_load(fc, load, {})
