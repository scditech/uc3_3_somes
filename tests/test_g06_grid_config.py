"""G06 part A (DD-01, DD-08): grid connection values without code defaults."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from pieces.common_somes.architecture import (
    build_technical_validation_bundle,
    corrected_operating_plan,
    validate_grid_feasibility,
)
from pieces.common_somes.connectors import GridConfigError, load_grid_constraints

FULL = {"import_limit_kw": 50, "export_limit_kw": 25, "inverter_limit_kw": 40, "connection_capacity_kw": 63}


def _plan(imp: float, exp: float) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "datetime": pd.date_range("2026-10-15", periods=2, freq="15min"),
            "grid_import_kw": [imp, 0.0],
            "grid_export_kw": [0.0, exp],
            "battery_kw": [0.0, 0.0],
            "soc_pct": [50.0, 50.0],
        }
    )


def test_missing_keys_stop_without_defaults():
    with pytest.raises(GridConfigError, match="CFG-001 \\(G06\\).*inverter_limit_kw, connection_capacity_kw"):
        load_grid_constraints(None, {"mrk": {"contract_kw": 50}, "grid": {"export_limit_kw": 25}})
    with pytest.raises(GridConfigError, match="import_limit_kw, export_limit_kw"):
        load_grid_constraints(None, {})


def test_null_is_no_limit_and_zero_is_hard_cap():
    grid = load_grid_constraints(None, {"grid": {**FULL, "export_limit_kw": None, "import_limit_kw": 0}})
    assert grid["export_limit_kw"] is None and grid["import_limit_kw"] == 0.0
    assert "null = no limit" in grid["sources"]["export_limit_kw"]
    # import limit 0 is checked (it used to be skipped like "no limit")
    res = validate_grid_feasibility(_plan(1.0, 0.0), import_limit_kw=0.0, export_limit_kw=None,
                                    connection_capacity_kw=None)
    assert not res["ok"] and "import 1.00 > limit 0.00" in res["violations"][0]
    # export without limit: no violation, and the corrected plan keeps it
    res = validate_grid_feasibility(_plan(0.0, 500.0), import_limit_kw=None, export_limit_kw=None,
                                    connection_capacity_kw=None)
    assert res["ok"]
    corrected, recs = corrected_operating_plan(
        _plan(0.0, 30.0), energy_kwh=50.0, max_c_rate=0.5,
        grid={"import_limit_kw": None, "export_limit_kw": None, "inverter_limit_kw": None,
              "connection_capacity_kw": None},
    )
    assert recs == [] and float(corrected["grid_export_kw"].max()) == 30.0


def test_precedence_and_sources(tmp_path: Path):
    path = tmp_path / "grid_constraints.json"
    path.write_text(json.dumps({"grid": {"import_limit_kw": 45, "inverter_limit_kw": 40}}), encoding="utf-8")
    cfg = {"mrk": {"contract_kw": 50}, "grid": {"import_limit_kw": 99, "export_limit_kw": 25,
                                                "connection_capacity_kw": 63, "inverter_limit_kw": 40}}
    grid = load_grid_constraints(path, cfg)
    assert grid["import_limit_kw"] == 45.0  # file wins over scenario
    assert grid["sources"]["import_limit_kw"] == "grid_constraints.json"
    assert grid["sources"]["export_limit_kw"] == "scenario_yaml:grid.export_limit_kw"
    # mrk.contract_kw wins over grid.import_limit_kw in the scenario
    grid = load_grid_constraints(None, cfg)
    assert grid["import_limit_kw"] == 50.0 and grid["sources"]["import_limit_kw"] == "scenario_yaml:mrk.contract_kw"
    # a resolved copy keeps the original sources when read again downstream
    copy = tmp_path / "resolved.json"
    copy.write_text(json.dumps(grid), encoding="utf-8")
    again = load_grid_constraints(copy, {})
    assert again["sources"] == grid["sources"] and again["import_limit_kw"] == 50.0


@pytest.mark.parametrize("value", [-1, "abc", float("nan")])
def test_invalid_values_fail(value):
    with pytest.raises(GridConfigError, match="CFG-001"):
        load_grid_constraints(None, {"grid": {**FULL, "export_limit_kw": value}})


def test_voltage_check_not_evaluated_without_short_circuit_power():
    grid = load_grid_constraints(None, {"grid": {**FULL, "voltage_band_pu": [0.95, 1.05]}})
    assert grid["voltage_check"] == "not_evaluated" and grid["short_circuit_power_mva"] is None
    bundle = build_technical_validation_bundle(_plan(10.0, 5.0), energy_kwh=50.0, max_c_rate=0.5, grid=grid)
    volt = bundle["voltage_band_check"]
    assert volt["status"] == "not_evaluated" and volt["ok"] and bundle["overall_ok"]


def test_voltage_group_is_complete_or_fails():
    with pytest.raises(GridConfigError, match="grid_r_x_ratio, power_factor, voltage_band_pu"):
        load_grid_constraints(None, {"grid": {**FULL, "short_circuit_power_mva": 5}})
    grid = load_grid_constraints(
        None,
        {"grid": {**FULL, "short_circuit_power_mva": 5, "grid_r_x_ratio": 1.0, "power_factor": 1.0,
                  "voltage_band_pu": [0.95, 1.05], "nominal_voltage_kv": 0.4}},
    )
    assert grid["voltage_check"] == "evaluated" and grid["nominal_voltage_kv"] == 0.4
    bundle = build_technical_validation_bundle(_plan(10.0, 5.0), energy_kwh=50.0, max_c_rate=0.5, grid=grid)
    assert bundle["voltage_band_check"]["status"] == "evaluated"
    assert bundle["voltage_band_check"]["min_voltage_pu"] is not None


def test_no_hidden_default_numbers_in_loader():
    """The loader must not carry the old demo numbers (420/350/400/500 kW, 25 MVA, 22 kV)."""
    import inspect

    src = inspect.getsource(load_grid_constraints)
    for old in ("420", "350", "400.0", "500.0", "25.0", "22.0"):
        assert old not in src


def test_demo_grid_with_fallback_on_is_labelled_demo(tmp_path: Path):
    """OI-20: the demo connection (420/350 kW) exists only with allow_demo_fallback=true and says so."""
    from pieces.common_somes.connectors import generate_demo_connectors
    from pieces.SomesConnectorsPiece.models import InputModel
    from pieces.SomesConnectorsPiece.piece import SomesConnectorsPiece

    src = tmp_path / "connectors"
    generate_demo_connectors(src, allow_demo=True, overwrite_existing=False)
    scen = tmp_path / "scenario.yaml"
    scen.write_text("site: {latitude: 48.17, longitude: 17.07}\n", encoding="utf-8")
    out = tmp_path / "out"
    out.mkdir()
    piece = SomesConnectorsPiece()
    piece.results_path = str(out)
    res = piece.piece_function(
        InputModel(connectors_dir=str(src), scenario_yaml=str(scen), weather_api_enabled=False,
                   prices_api_enabled=False, allow_demo_fallback=True),
        None,
    )
    grid = json.loads(Path(res.grid_constraints_json).read_text(encoding="utf-8"))
    assert grid["import_limit_kw"] == 420.0 and grid["voltage_check"] == "evaluated"
    manifest = json.loads((out / "connectors_manifest.json").read_text(encoding="utf-8"))
    assert manifest["provenance"]["grid_constraints"]["source"] == "demo"


def test_explicit_null_survives_downstream_reload_pr6(tmp_path: Path):
    """PR #6 review: a file-level null must not be re-enabled by scenario.yaml downstream."""
    voltage = {"short_circuit_power_mva": 5, "grid_r_x_ratio": 1.0, "power_factor": 1.0,
               "voltage_band_pu": [0.95, 1.05], "nominal_voltage_kv": 0.4}
    cfg = {"grid": {**FULL, **voltage}}
    path = tmp_path / "grid_constraints.json"
    path.write_text(json.dumps({**FULL, "short_circuit_power_mva": None, "nominal_voltage_kv": None,
                                "export_limit_kw": None}), encoding="utf-8")
    first = load_grid_constraints(path, cfg)  # node 106
    assert first["voltage_check"] == "not_evaluated" and first["short_circuit_power_mva"] is None
    assert first["nominal_voltage_kv"] is None and first["export_limit_kw"] is None
    copy = tmp_path / "resolved.json"
    copy.write_text(json.dumps(first), encoding="utf-8")
    again = load_grid_constraints(copy, cfg)  # nodes 114 / 116 with the same scenario
    assert again["voltage_check"] == "not_evaluated" and again["short_circuit_power_mva"] is None
    assert again["nominal_voltage_kv"] is None and again["export_limit_kw"] is None
    assert again["sources"] == first["sources"]
    # without any configuration the keys are still written explicitly
    plain = load_grid_constraints(None, {"grid": FULL})
    assert plain["short_circuit_power_mva"] is None and plain["sources"]["short_circuit_power_mva"] == "not configured"
    copy.write_text(json.dumps(plain), encoding="utf-8")
    assert load_grid_constraints(copy, cfg)["voltage_check"] == "not_evaluated"


@pytest.mark.parametrize("key,value", [("power_factor", 0), ("power_factor", 2), ("power_factor", -0.5),
                                       ("grid_r_x_ratio", 0)])
def test_voltage_values_out_of_range_fail_pr6(key, value):
    """PR #6 review: cos phi outside (0, 1] or R/X <= 0 must not be clamped silently."""
    voltage = {"short_circuit_power_mva": 5, "grid_r_x_ratio": 1.0, "power_factor": 0.95,
               "voltage_band_pu": [0.95, 1.05]}
    load_grid_constraints(None, {"grid": {**FULL, **voltage}})  # valid baseline
    with pytest.raises(GridConfigError, match=f"CFG-001 \\(G06\\): {key}"):
        load_grid_constraints(None, {"grid": {**FULL, **voltage, key: value}})


def test_stale_demo_grid_is_refreshed_real_file_untouched_pr6(tmp_path: Path):
    """PR #6 review: a 0.4.2 demo grid file (no power_factor) is regenerated; a real file is kept."""
    from pieces.common_somes.connectors import DEMO_MARKER, generate_demo_connectors

    old_demo = {"import_limit_kw": 420.0, "export_limit_kw": 350.0, "inverter_limit_kw": 400.0,
                "connection_capacity_kw": 500.0, "voltage_band_pu": [0.95, 1.05],
                "short_circuit_power_mva": 25.0, "grid_r_x_ratio": 0.5, "nominal_voltage_kv": 22.0}
    demo_dir = tmp_path / "demo"
    demo_dir.mkdir()
    (demo_dir / "grid_constraints.json").write_text(json.dumps(old_demo), encoding="utf-8")
    (demo_dir / DEMO_MARKER).write_text(json.dumps({"keys": ["grid_constraints"]}), encoding="utf-8")
    written = generate_demo_connectors(demo_dir, allow_demo=True, overwrite_existing=False)
    grid = load_grid_constraints(written["grid_constraints"], {})
    assert grid["power_factor"] == 1.0 and grid["voltage_check"] == "evaluated"

    real_dir = tmp_path / "real"
    real_dir.mkdir()
    real = json.dumps(FULL)
    (real_dir / "grid_constraints.json").write_text(real, encoding="utf-8")
    generate_demo_connectors(real_dir, allow_demo=True, overwrite_existing=False)
    assert (real_dir / "grid_constraints.json").read_text(encoding="utf-8") == real
