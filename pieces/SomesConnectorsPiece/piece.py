"""SoMES Data Connectors — ingest weather, PV, BESS, grid, flexible loads."""
from __future__ import annotations

import json
import sys
import traceback
from pathlib import Path

import pandas as pd

try:
    from domino.base_piece import BasePiece
except ModuleNotFoundError:
    from local_compat.base_piece import BasePiece

from .models import InputModel, OutputModel

try:
    from common import onedata_io as od
except ModuleNotFoundError:
    try:
        from pieces.common import onedata_io as od
    except ModuleNotFoundError:
        od = None



class SomesConnectorsPiece(BasePiece):
    """Module 1 connectors for SoMES-specific operational data categories.

    Resolution order per dataset: explicit file, CSV endpoint, live provider API,
    cached copy, synthetic fixture. The provenance of every dataset is recorded in
    the manifest and every dataset is profiled by the quality checks.
    """

    def piece_function(self, input_data: InputModel, secrets_data=None) -> OutputModel:
        _stage = None
        _run_id = None
        if od is not None:
            input_data, _stage = od.stage_inputs(input_data, secrets_data)
            _run_id = od.resolve_run_id(
                input_data, secrets_data, generate=True, results_path=getattr(self, "results_path", None)
            )
            if hasattr(input_data, "run_id") and _run_id and not getattr(input_data, "run_id", ""):
                try:
                    input_data.run_id = _run_id
                except Exception:
                    pass
        repo_root = Path(__file__).resolve().parents[2]
        if str(repo_root) not in sys.path:
            sys.path.insert(0, str(repo_root))
        from pieces.common_somes.connectors import (
            CONNECTOR_FILES,
            demo_generated_keys,
            fetch_prices_okte,
            fetch_weather_open_meteo,
            generate_demo_connectors,
            resolve_connector,
        )
        from pieces.common_somes.quality import (
            build_quality_bundle,
            missing_data_frame,
            quality_indicator_frame,
        )

        out_dir = Path(self.results_path or input_data.connectors_dir or ".")
        out_dir.mkdir(parents=True, exist_ok=True)
        src = Path(input_data.connectors_dir) if input_data.connectors_dir else out_dir
        src.mkdir(parents=True, exist_ok=True)
        log_path = out_dir / "somes_connectors.log"

        def _log(msg: str) -> None:
            text = f"[SomesConnectorsPiece] {msg}"
            print(text, flush=True)
            with log_path.open("a", encoding="utf-8") as f:
                f.write(text + "\n")

        try:
            from pieces.common_somes.scenario_site import (
                apply_scenario_site_to_mapping,
                load_scenario_yaml,
            )

            cfg = load_scenario_yaml(getattr(input_data, "scenario_yaml", "") or "")
            if cfg:
                applied = apply_scenario_site_to_mapping(
                    {
                        "latitude": float(input_data.latitude),
                        "longitude": float(input_data.longitude),
                    },
                    cfg,
                    kwp_key=None,
                    tilt_key=None,
                )
                try:
                    input_data.latitude = float(applied["latitude"])
                    input_data.longitude = float(applied["longitude"])
                except Exception:
                    object.__setattr__(input_data, "latitude", float(applied["latitude"]))
                    object.__setattr__(input_data, "longitude", float(applied["longitude"]))
                _log(
                    f"Applied site from scenario_yaml: lat={input_data.latitude} lon={input_data.longitude}"
                )

            weather_fetch = None
            if input_data.weather_api_enabled:
                def weather_fetch():  # noqa: E306 - local closure keeps provider args together
                    return fetch_weather_open_meteo(
                        latitude=float(input_data.latitude),
                        longitude=float(input_data.longitude),
                        forecast_days=int(input_data.forecast_days),
                    )

            prices_fetch = None
            if input_data.prices_api_enabled:
                def prices_fetch():  # noqa: E306
                    return fetch_prices_okte(lookback_days=int(input_data.prices_lookback_days))

            provenance: dict[str, dict[str, str]] = {}
            live_used = 0
            synthetic = demo_generated_keys(src)
            for key, url, fetcher in (
                ("weather_forecast", input_data.weather_url, weather_fetch),
                ("prices_history", input_data.prices_url, prices_fetch),
                ("pv_production", input_data.pv_production_url, None),
                ("bess_telemetry", input_data.bess_telemetry_url, None),
            ):
                existing = src / CONNECTOR_FILES[key]
                info = resolve_connector(
                    key,
                    out_dir=src,
                    url=url,
                    local_path=existing if (existing.is_file() and key not in synthetic) else None,
                    live_fetch=fetcher,
                    allow_demo=bool(input_data.allow_demo_fallback),
                )
                provenance[key] = {"source": info["source"], "detail": info["detail"]}
                if info["source"] in ("url", "live_api"):
                    live_used += 1
                if info["attempts"]:
                    for attempt in info["attempts"]:
                        _log(f"{key}: {attempt}")
                _log(f"{key} resolved from {info['source']} ({info['detail']})")

            files = generate_demo_connectors(
                src,
                overwrite_existing=False,
                allow_demo=bool(input_data.allow_demo_fallback),
            )
            allow_demo = bool(input_data.allow_demo_fallback)
            demo_keys = demo_generated_keys(src) if not allow_demo else set()
            for key in provenance:
                provenance[key].setdefault("source", "demo")

            # Publish resolved connector files into the piece results directory.
            # Copilot review #8: with the fallback off, files marked as synthetic by an
            # earlier run are never published.
            for key, name in CONNECTOR_FILES.items():
                src_path = src / name
                if not src_path.is_file() or key in demo_keys:
                    continue
                target = out_dir / name
                if src_path.resolve() != target.resolve():
                    target.write_bytes(src_path.read_bytes())
                files[key] = target

            if not allow_demo:
                grid_key, flex_key = "grid_constraints", "flexible_loads"
                grid_out = out_dir / CONNECTOR_FILES[grid_key]
                # G19: the import and the export limit must come from the site – from
                # grid_constraints.json (also nested under "grid") or from scenario_yaml
                # grid.* / mrk.* (Copilot review #10). A file without limits (e.g. {})
                # must not fall through to the 420/350 kW defaults (PR #2 review).
                grid_cfg = (cfg or {}).get("grid") or {}
                mrk_cfg = (cfg or {}).get("mrk") or {}
                has_import = grid_cfg.get("import_limit_kw") is not None or mrk_cfg.get("contract_kw") is not None
                has_export = grid_cfg.get("export_limit_kw") is not None
                if grid_key in files:
                    try:
                        raw_grid = json.loads(Path(files[grid_key]).read_text(encoding="utf-8")) or {}
                    except (json.JSONDecodeError, OSError) as exc:
                        raise ValueError(f"G19: grid_constraints.json is not valid JSON: {exc}") from exc
                    if not isinstance(raw_grid, dict):
                        raise ValueError(
                            f"G19: grid_constraints.json is not a JSON object ({type(raw_grid).__name__})"
                        )
                    nested = raw_grid.get("grid") if isinstance(raw_grid.get("grid"), dict) else {}
                    merged_grid = {**nested, **{k: v for k, v in raw_grid.items() if k != "grid"}}
                    has_import = has_import or merged_grid.get("import_limit_kw") is not None
                    has_export = has_export or merged_grid.get("export_limit_kw") is not None
                if not (has_import and has_export):
                    if grid_key in files:
                        why = "has no import/export limit"
                    elif grid_key in demo_keys:
                        why = "is marked as a demo fixture"
                    else:
                        why = "is missing"
                    raise ValueError(
                        f"G19: grid_constraints.json {why} and allow_demo_fallback=false, and scenario.yaml "
                        "does not complete it (grid.import_limit_kw or mrk.contract_kw, and grid.export_limit_kw). "
                        "Put the site connection limits in inputs/connectors/ or in scenario.yaml."
                    )
                if grid_key not in files:
                    from pieces.common_somes.connectors import load_grid_constraints

                    limits = load_grid_constraints(None, cfg)
                    limits.update({"format": "somes_grid_constraints_v1", "source": "scenario_yaml"})
                    grid_out.write_text(json.dumps(limits, indent=2), encoding="utf-8")
                    files[grid_key] = grid_out
                    provenance[grid_key] = {"source": "scenario_yaml", "detail": "grid.* / mrk.* of scenario_yaml"}
                    _log("grid_constraints.json written from scenario_yaml limits")
                if flex_key not in files:
                    # Copilot review #11 / DD-18: no flexible loads configured = explicit empty list,
                    # so downstream staging never points to a missing file.
                    flex_out = out_dir / CONNECTOR_FILES[flex_key]
                    flex_out.write_text(json.dumps({
                        "format": "somes_flexible_loads_v1",
                        "loads": [],
                        "notes": "No flexible loads configured for the site (DD-18); written by SomesConnectorsPiece.",
                    }, indent=2), encoding="utf-8")
                    files[flex_key] = flex_out
                    provenance[flex_key] = {"source": "empty", "detail": "no flexible loads configured"}
                    _log("flexible_loads.json: none configured – empty list written")

            prices_out = out_dir / CONNECTOR_FILES["prices_history"]
            if prices_out.is_file() and "prices_history" not in provenance:
                provenance["prices_history"] = {"source": "file", "detail": str(prices_out)}

            datasets: dict[str, pd.DataFrame] = {}
            for key in ("weather_forecast", "pv_production", "bess_telemetry", "prices_history"):
                path = out_dir / CONNECTOR_FILES[key]
                if path.is_file():
                    datasets[key] = pd.read_csv(path)
            bundle = build_quality_bundle(datasets)
            bundle["provenance"] = provenance
            quality_path = out_dir / "connectors_data_quality.json"
            quality_path.write_text(json.dumps(bundle, indent=2, ensure_ascii=False), encoding="utf-8")
            indicators_path = out_dir / "data_quality_indicators.csv"
            quality_indicator_frame(bundle).to_csv(indicators_path, index=False)
            missing_path = out_dir / "missing_data_report.csv"
            missing_data_frame(bundle).to_csv(missing_path, index=False)

            manifest = {
                "format": "somes_connectors_manifest_v2",
                "workflow_type": "SoMES",
                "files": {k: str((out_dir / Path(v).name).as_posix()) for k, v in files.items()},
                "provenance": provenance,
                "live_sources_used": live_used,
                "data_quality_severity": bundle["overall_severity"],
            }
            manifest_path = out_dir / "connectors_manifest.json"
            manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
            _log(
                f"Ready connectors: {list(files)}; live sources={live_used}; "
                f"quality={bundle['overall_severity']}"
            )
            _piece_out = OutputModel(
                message=f"SoMES connectors ready (live={live_used}, quality={bundle['overall_severity']})",
                connectors_manifest_json=str(manifest_path),
                weather_forecast_csv=str(out_dir / "weather_forecast.csv"),
                pv_production_csv=str(out_dir / "pv_production_measurements.csv"),
                bess_telemetry_csv=str(out_dir / "bess_telemetry.csv"),
                prices_csv=str(prices_out) if prices_out.is_file() else "",
                grid_constraints_json=str(out_dir / "grid_constraints.json"),
                flexible_loads_json=str(out_dir / "flexible_loads.json"),
                data_quality_report_json=str(quality_path),
                data_quality_indicators_csv=str(indicators_path),
                missing_data_report_csv=str(missing_path),
                live_sources_used=live_used,
            )
            if od is not None:
                if hasattr(_piece_out, 'run_id') and _run_id and not getattr(_piece_out, 'run_id', ''):
                    try:
                        _piece_out.run_id = _run_id
                    except Exception:
                        pass
                return od.finish_piece(
                    _piece_out, self.results_path, secrets_data, "SomesConnectorsPiece", _stage, run_id=_run_id
                )
            if _stage is not None:
                _stage.cleanup()
            return _piece_out
        except Exception as exc:
            (out_dir / "somes_connectors_error.txt").write_text(traceback.format_exc(), encoding="utf-8")
            _log(f"ERROR: {exc}")
            raise
