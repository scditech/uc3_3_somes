"""R1 guards for DD-17: planning day (G21) and UTC/local time base of the PV forecast (G30)."""
from __future__ import annotations

from datetime import date, datetime
from pathlib import Path

import pandas as pd
import pytest

from pieces.OpenMeteoPVDataPiece.piece import (
    _expected_steps,
    _forecast_days,
    _last_reading,
    _utc_date_range,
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
    day, src, last = _resolve_plan_day("", str(hist), None, "2026-10-25")
    assert day == date(2026, 10, 15) and src.startswith("plan_day_reference_csv")
    assert last == datetime(2026, 10, 14, 23, 45)
    # explicit run parameter wins
    assert _resolve_plan_day("2026-10-20", str(hist), None, "2026-10-25")[0] == date(2026, 10, 20)
    # legacy fallback is still possible but labelled
    day, src, last = _resolve_plan_day("", "", None, "2026-10-25")
    assert day == date(2026, 10, 26) and "legacy" in src and last is None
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


def test_incomplete_last_meter_day_is_covered_review9(tmp_path: Path):
    """Copilot review #9: history ends 14.10. 12:00 -> load forecast starts 12:15 the same day,
    so the PV forecast must cover the rest of 14.10. too."""
    hist = tmp_path / "load.csv"
    pd.DataFrame({"datetime": pd.date_range("2026-10-14 00:00", "2026-10-14 12:00", freq="15min"),
                  "load_kw": 1.0}).to_csv(hist, index=False)
    day, _, last = _resolve_plan_day("", str(hist), None, "2026-10-25")
    assert day == date(2026, 10, 15) and last == datetime(2026, 10, 14, 12, 0)
    assert _forecast_days(day, last) == (date(2026, 10, 14), date(2026, 10, 16))
    recs = _records_to_local(_utc_records("2026-10-13 22:00", 3 * 96), TZ)
    kept = _select_plan_days(recs, day, TZ, last_reading=last)
    assert sorted({r["datetime"][:10] for r in kept}) == ["2026-10-14", "2026-10-15", "2026-10-16"]
    # forecast starting only at 15.10. -> the rest of 14.10. is missing -> stop
    late = _records_to_local(_utc_records("2026-10-14 22:00", 2 * 96), TZ)
    with pytest.raises(ValueError, match="misses the rest of the last meter day 2026-10-14"):
        _select_plan_days(late, day, TZ, last_reading=last)
    # a complete last day (23:45) needs nothing of that day
    assert _forecast_days(day, datetime(2026, 10, 14, 23, 45)) == (date(2026, 10, 15), date(2026, 10, 16))


def test_utc_dates_from_local_midnights_review4():
    """Copilot review #4: UTC fetch window from local day boundaries, also far from UTC."""
    assert _utc_date_range(date(2026, 10, 15), date(2026, 10, 16), TZ) == (date(2026, 10, 14), date(2026, 10, 16))
    # Honolulu UTC-10: local 16.10. 24:00 = 17.10. 10:00 UTC
    assert _utc_date_range(date(2026, 10, 15), date(2026, 10, 16), "Pacific/Honolulu") == (
        date(2026, 10, 15), date(2026, 10, 17))


def test_last_reading_over_all_files_and_departments_review2(tmp_path: Path):
    """Copilot review #2: a folder is read completely; per department the earliest last reading."""
    d = tmp_path / "load_input"
    d.mkdir()
    pd.DataFrame({"datetime": ["2026-10-14 23:45:00"], "department_id": ["a"], "load_kw": [1]}).to_csv(d / "load_a.csv", index=False)
    pd.DataFrame({"datetime": ["2026-10-15 23:45:00"], "department_id": ["b"], "load_kw": [1]}).to_csv(d / "load_b.csv", index=False)
    assert _last_reading(str(d)) == datetime(2026, 10, 14, 23, 45)
    pd.DataFrame({"datetime": ["2026-10-15 23:45:00"], "load_kw": [1]}).to_csv(d / "load_a.csv", index=False)
    pd.DataFrame({"datetime": ["2026-10-14 10:00:00"], "load_kw": [1]}).to_csv(d / "load_b.csv", index=False)
    # without department_id each file is its own department (as in FetchEnergyDataPiece)
    assert _last_reading(str(d)) == datetime(2026, 10, 14, 10, 0)


def test_coarser_forecast_grid_is_rejected_review5(tmp_path: Path):
    """Copilot review #5: hourly forecast against a 15-min load would zero 3/4 of the PV."""
    load = _load(tmp_path / "load.csv", "2026-10-15")
    fc = pd.DataFrame({"datetime": pd.date_range("2026-10-15 00:00", periods=24, freq="1h"), "pv_kw": 5.0})
    with pytest.raises(ValueError, match="coarser than the load step"):
        PvoutToVirtualSolarPiece._align_to_load(fc, load, {})


def test_last_reading_keeps_files_without_department_id(tmp_path: Path):
    """PR #2 review: a file without department_id gets its id from the file name, like FetchEnergyDataPiece."""
    d = tmp_path / "load_input"
    d.mkdir()
    pd.DataFrame({"datetime": ["2026-10-15 23:45:00"], "department_id": ["a"], "load_kw": [1]}).to_csv(d / "load_a.csv", index=False)
    pd.DataFrame({"datetime": ["2026-10-14 12:00:00"], "load_kw": [1]}).to_csv(d / "load_tc.csv", index=False)
    assert _last_reading(str(d)) == datetime(2026, 10, 14, 12, 0)
