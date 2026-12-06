"""Guards for the R1 correctness fixes vs SoMES 0.2.7 gaps."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from pieces.common_somes.architecture import operational_kpis_from_dispatch
from pieces.common_somes.connectors import generate_demo_connectors


def test_self_consumption_includes_pv_stored_in_battery(tmp_path: Path):
    n = 4
    plan = pd.DataFrame(
        {
            "datetime": pd.date_range("2026-10-26", periods=n, freq="15min"),
            "grid_import_kw": [0, 0, 0, 0],
            "grid_export_kw": [0, 0, 10, 0],
            "battery_kw": [-20, 0, 0, 10],
            "soc_pct": [50, 55, 55, 52],
        }
    )
    pv = np.array([40.0, 40.0, 40.0, 0.0])
    load = np.array([20.0, 40.0, 30.0, 10.0])
    kpis = operational_kpis_from_dispatch(
        plan, dt_h=0.25, pv_kw=pv, load_kw=load, energy_kwh=100.0
    )
    # PV energy = 30 kWh, export = 2.5 kWh → self-cons = (30-2.5)/30
    assert kpis["self_consumption_ratio"] == round(27.5 / 30.0, 4)
    assert kpis["battery_full_cycles"] == round(10.0 * 0.25 / 100.0, 4)


def test_no_demo_grid_when_fallback_off(tmp_path: Path):
    written = generate_demo_connectors(tmp_path, allow_demo=False, overwrite_existing=False)
    assert "grid_constraints" not in written
    assert "flexible_loads" not in written
    assert not (tmp_path / "grid_constraints.json").exists()


def test_demo_grid_when_fallback_on(tmp_path: Path):
    written = generate_demo_connectors(tmp_path, allow_demo=True, overwrite_existing=False)
    raw = json.loads(Path(written["grid_constraints"]).read_text(encoding="utf-8"))
    assert raw["import_limit_kw"] == 420.0


def test_load_grid_constraints_reads_nested_grid(tmp_path: Path):
    from pieces.common_somes.connectors import load_grid_constraints

    path = tmp_path / "grid_constraints.json"
    path.write_text(
        json.dumps(
            {
                "format": "somes_grid_constraints_v1",
                "grid": {
                    "export_limit_kw": 0.0,
                    "import_limit_kw": 500.0,
                    "connection_capacity_kw": 500.0,
                    "inverter_limit_kw": 400.0,
                },
            }
        ),
        encoding="utf-8",
    )
    grid = load_grid_constraints(path, {"grid": {"import_limit_kw": 420.0, "export_limit_kw": 350.0}})
    assert grid["import_limit_kw"] == 500.0
    assert grid["export_limit_kw"] == 0.0


def test_lp_dispatch_does_not_circulate_import_and_export():
    from pieces.common_somes.dispatch import lp_battery_dispatch

    n = 8
    result = lp_battery_dispatch(
        load_kw=np.full(n, 70.0),
        pv_kw=np.zeros(n),
        price=np.full(n, 0.04),
        dt_h=0.25,
        energy_kwh=400.0,
        max_charge_kw=200.0,
        max_discharge_kw=200.0,
        eta_c=0.95,
        eta_d=0.95,
        initial_soc_pct=50.0,
        import_limit_kw=420.0,
        export_limit_kw=350.0,
        export_price=0.05,
    )
    both = (result["grid_import_kw"] > 1e-3) & (result["grid_export_kw"] > 1e-3)
    assert not both.any()


def test_demo_fallback_off_by_default_oi20(tmp_path: Path):
    """OI-20: without an explicit opt-in no synthetic connector data is produced."""
    from pieces.SomesConnectorsPiece.models import InputModel
    from pieces.common_somes.connectors import resolve_connector

    assert InputModel.model_fields["allow_demo_fallback"].default is False

    written = generate_demo_connectors(tmp_path, overwrite_existing=False)
    assert written == {}
    # only the (empty) connectors manifest may exist, no data files
    assert sorted(p.name for p in tmp_path.iterdir()) in ([], ["connectors_manifest.json"])
    assert json.loads((tmp_path / "connectors_manifest.json").read_text(encoding="utf-8"))["files"] == {}

    try:
        resolve_connector("weather_forecast", out_dir=tmp_path)
    except FileNotFoundError as exc:
        assert "demo fallback is disabled" in str(exc)
    else:
        raise AssertionError("missing connector without demo fallback must fail")


def test_domino_import_keeps_demo_fallback_off_oi20():
    """OI-20: the workflow import sets the switch off and its schema default is off too."""
    raw = json.loads((Path(__file__).resolve().parents[1] / "domino_import" / "UC3.3_SOMES.json").read_text(encoding="utf-8"))
    schemas = [p["input_schema"]["properties"]["allow_demo_fallback"]
               for p in raw["workflowPieces"].values()
               if "allow_demo_fallback" in p.get("input_schema", {}).get("properties", {})]
    values = [d["inputs"]["allow_demo_fallback"]["value"]
              for d in raw["workflowPiecesData"].values() if "allow_demo_fallback" in d.get("inputs", {})]
    assert schemas and all(s["default"] is False for s in schemas)
    assert values and all(v is False for v in values)


def _day(n: int = 96) -> pd.Series:
    return pd.Series(pd.date_range("2026-10-15", periods=n, freq="15min"))


def test_empty_flexible_loads_keep_headers_g37(tmp_path: Path):
    """DD-18/G37: a site without flexible loads is valid; outputs keep their header."""
    from pieces.common_somes.architecture import (
        FLEX_ACTIVATION_COLUMNS, FLEX_SCHEDULE_COLUMNS, read_flex_activation, schedule_flexible_loads)

    plan, act = schedule_flexible_loads(_day(), np.full(96, 0.1), [], base_load_kw=np.full(96, 2.0))
    assert list(plan.columns) == FLEX_SCHEDULE_COLUMNS and len(plan) == 96
    assert float(plan["flexible_net_kw"].abs().sum()) == 0.0
    act_path = tmp_path / "flexible_load_activation_plan.csv"
    act.to_csv(act_path, index=False)
    back = pd.read_csv(act_path)  # 0.3.4: EmptyDataError here
    assert list(back.columns) == FLEX_ACTIVATION_COLUMNS and back.empty
    # header-less file written by 0.3.4 is still accepted downstream
    legacy = tmp_path / "legacy.csv"
    legacy.write_text("\n", encoding="utf-8")
    assert read_flex_activation(legacy).empty
    assert read_flex_activation(tmp_path / "missing.csv").empty


def test_flexible_shift_is_energy_neutral_g12():
    """DD-18/G12: the shifted block is moved, not added on top of the forecast."""
    from pieces.common_somes.architecture import schedule_flexible_loads

    base = np.full(96, 3.0)
    price = np.full(96, 0.20)
    price[52:60] = 0.05  # cheapest 13:00-15:00
    load = {"load_id": "tc", "flexible_kw": 4.0, "duration_hours": 2.0,
            "earliest_start": "06:00", "latest_end": "20:00"}
    plan, act = schedule_flexible_loads(_day(), price, [load], base_load_kw=base)
    dt_h = 0.25
    assert act.loc[0, "start_datetime"] == "2026-10-15 13:00:00"
    assert act.loc[0, "shifted_energy_kwh"] == 8.0 and act.loc[0, "removed_from_base_kwh"] == 8.0
    assert abs(float(plan["flexible_net_kw"].sum() * dt_h)) < 1e-9          # day energy unchanged
    assert float((base + plan["flexible_net_kw"]).min()) >= 0.0               # never below 0 kW
    mins = pd.DatetimeIndex(plan["datetime"]).hour * 60 + pd.DatetimeIndex(plan["datetime"]).minute
    outside = (mins < 6 * 60) | (mins > 20 * 60)
    assert float(plan.loc[outside, "flexible_removed_kw"].sum()) == 0.0       # removed only inside the window


def test_flexible_shift_baseline_start_and_shortfall_g12():
    from pieces.common_somes.architecture import schedule_flexible_loads

    price = np.full(96, 0.20)
    price[8:16] = 0.05  # cheapest 02:00-04:00
    load = {"load_id": "tc", "flexible_kw": 4.0, "duration_hours": 1.0, "earliest_start": "00:00",
            "latest_end": "23:59", "baseline_start": "18:00"}
    plan, act = schedule_flexible_loads(_day(), price, [load], base_load_kw=np.full(96, 5.0))
    removed = plan.set_index("datetime")["flexible_removed_kw"]
    assert list(removed[removed > 0].index.strftime("%H:%M")) == ["18:00", "18:15", "18:30", "18:45"]
    assert act.loc[0, "removed_from_base_kwh"] == 4.0 and act.loc[0, "reason"] == ""

    # base too small to absorb the block -> reported, never negative
    plan, act = schedule_flexible_loads(_day(), price, [load], base_load_kw=np.full(96, 1.0))
    assert act.loc[0, "removed_from_base_kwh"] == 1.0 and act.loc[0, "shifted_energy_kwh"] == 4.0
    assert "len 1.00 z 4.00 kWh" in act.loc[0, "reason"]
    assert float((1.0 + plan["flexible_net_kw"]).min()) >= 0.0
