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

import json
import pandas as pd
from pathlib import Path
import traceback


def _read_somes_long_load(path: Path):
    """(frame, report) when ``path`` is a somes_long dataset/file, else None (DD-23)."""
    import os
    import sys

    repo_root = Path(__file__).resolve().parents[2]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    from pieces.common_somes.somes_long import read_load_frame

    return read_load_frame(path, site_timezone=os.environ.get("SOMES_SITE_TIMEZONE") or None)


def _to_numeric_series(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s.astype(str).str.replace(",", ".", regex=False), errors="coerce")


def _pick_datetime_column(df: pd.DataFrame) -> str | None:
    aliases = {"datetime", "date time", "date_time", "timestamp", "time"}
    for c in df.columns:
        norm = str(c).replace("\ufeff", "").strip().lower()
        if norm in aliases:
            return c
    return None


def _parse_datetimes(values: pd.Series) -> pd.Series:
    """Parse timestamps ISO-first.

    Falling straight through to ``dayfirst=True`` silently rewrites ISO dates
    such as 2025-11-01 into 11 January, which shreds the timeline and shows up
    only later as enormous gaps in the data-quality report.
    """
    text = values.astype(str).str.strip()
    iso = pd.to_datetime(text, format="ISO8601", errors="coerce")
    if iso.notna().any():
        return iso
    european = pd.to_datetime(text, format="%d.%m.%y %H:%M", errors="coerce")
    if european.notna().any():
        return european
    return pd.to_datetime(text, dayfirst=True, errors="coerce")


def _normalize_load_frame(raw: pd.DataFrame, source_name: str) -> pd.DataFrame:
    dt_col = _pick_datetime_column(raw)
    if dt_col is None:
        raise ValueError(f"{source_name}: missing datetime column")

    df = raw.copy()
    df["datetime"] = _parse_datetimes(df[dt_col])
    df = df.dropna(subset=["datetime"])
    if dt_col != "datetime":
        df = df.drop(columns=[dt_col])

    if "load_kw" in df.columns:
        # P8/GEN-E01-US06: chýbajúce hodnoty spotreby NENAHRÁDZAME nulou — necháme
        # NaN a nahlásime ich (ďalej rieši data-quality krok). Tiché nulovanie by
        # skreslilo spotrebu a porušuje princíp "no silent defaults".
        df["load_kw"] = _to_numeric_series(df["load_kw"])
        _missing = int(df["load_kw"].isna().sum())
        if _missing:
            print(f"[WARN] {source_name}: {_missing} chýbajúcich hodnôt load_kw ponechaných ako NaN (nenulované)")
        if "department_id" not in df.columns:
            dept = source_name.replace("load_", "") or "default"
            df["department_id"] = dept if dept != "load" else "default"
        return df[["datetime", "department_id", "load_kw"]]

    reserved = {"department_id", "price_eur_kwh", "price_eur_mwh"}
    value_cols = [c for c in df.columns if c not in reserved]
    if not value_cols:
        raise ValueError(f"{source_name}: no load columns found")

    long = df.melt(
        id_vars=["datetime"],
        value_vars=value_cols,
        var_name="department_id",
        value_name="load_kw",
    )
    long["department_id"] = long["department_id"].astype(str).str.strip().str.replace("prikon ", "", case=False)
    # P8/GEN-E01-US06: nenulovať chýbajúce hodnoty — ponechať NaN a nahlásiť.
    long["load_kw"] = _to_numeric_series(long["load_kw"])
    _missing = int(long["load_kw"].isna().sum())
    if _missing:
        print(f"[WARN] {source_name}: {_missing} chýbajúcich hodnôt load_kw ponechaných ako NaN (nenulované)")
    return long[["datetime", "department_id", "load_kw"]]


def _log(results_path: str | None, message: str) -> None:
    print(message)
    if not results_path:
        return
    p = Path(results_path)
    p.mkdir(parents=True, exist_ok=True)
    with open(p / "fetch_energy_data.log", "a", encoding="utf-8") as f:
        f.write(message + "\n")


class FetchEnergyDataPiece(BasePiece):
    """
    Load and merge energy CSV files from shared storage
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
        try:
            _log(self.results_path, "[INFO] FetchEnergyDataPiece started")
            _log(self.results_path, f"[INFO] Load CSV: {input_data.load_csv}")
            _log(self.results_path, f"[INFO] Prices CSV: {input_data.prices_csv}")

            load_csv = Path(input_data.load_csv)
            prices_csv = Path(input_data.prices_csv)

            prices_df = pd.DataFrame()
            if prices_csv and prices_csv.is_file():
                prices_df = pd.read_csv(prices_csv, parse_dates=["datetime"])
                prices_df = prices_df.set_index("datetime")
            else:
                _log(self.results_path, "[WARN] Prices CSV not found; continuing without price columns")

            # DD-23: a somes_long dataset (e.g. reference/UMMS_SAV_ref_v1.0) is converted by the
            # somes_long reader to the load frame of this workflow (site local time, R1).
            somes_long = _read_somes_long_load(load_csv)
            if somes_long is not None:
                frame, report = somes_long
                _log(self.results_path, "[INFO] somes_long dataset: " + json.dumps(report, ensure_ascii=False))
                (Path(self.results_path) / "somes_long_adapter_report.json").write_text(
                    json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
                load_df = frame.set_index("datetime")
                part = load_df.join(prices_df, how="left").reset_index() if not prices_df.empty else load_df.reset_index()
                load_files = []
                merged_parts = [part]
            elif load_csv.is_dir():
                load_files = sorted(load_csv.glob("load*.csv"))
                if not load_files:
                    load_files = [p for p in sorted(load_csv.glob("*.csv")) if "price" not in p.name.lower()]
            elif load_csv.is_file():
                load_files = [load_csv]
            else:
                load_files = []
            if somes_long is None and not load_files:
                message = f"No load CSV files found at: {load_csv}"
                _log(self.results_path, f"[ERROR] {message}")
                raise FileNotFoundError(
                    f"{message}. Check Domino Settings → Storage Source = Local "
                    "and that the path exists under /home/shared_storage."
                )

            if somes_long is None:
                _log(self.results_path, "[INFO] Reading CSV files")
                merged_parts = []
            for lf in load_files:
                raw = pd.read_csv(lf, sep=None, engine="python")
                if len(raw.columns) == 1 and ";" in str(raw.columns[0]):
                    raw = pd.read_csv(lf, sep=";")
                load_df = _normalize_load_frame(raw, lf.stem).set_index("datetime")
                if not prices_df.empty:
                    part = load_df.join(prices_df, how="left").reset_index()
                else:
                    part = load_df.reset_index()
                merged_parts.append(part)

            _log(self.results_path, "[INFO] Merging data")
            merged_df = pd.concat(merged_parts, ignore_index=True)
            merged_df = merged_df.sort_values(["department_id", "datetime"]).reset_index(drop=True)

            if "price_eur_mwh" in merged_df.columns:
                merged_df["price_eur_mwh"] = merged_df.groupby("department_id")["price_eur_mwh"].ffill().bfill()
            if "price_eur_kwh" in merged_df.columns:
                merged_df["price_eur_kwh"] = merged_df.groupby("department_id")["price_eur_kwh"].ffill().bfill()

            output_path = Path(self.results_path) / "merged_energy_data.parquet"
            csv_path = Path(self.results_path) / "merged_energy_data.csv"
            merged_df.to_parquet(output_path, index=False)
            merged_df.to_csv(csv_path, index=False)

            _log(self.results_path, f"[SUCCESS] Data merged, rows: {len(merged_df)}")
            _log(self.results_path, f"[SUCCESS] Output written to {output_path}")

            self.display_result = {"file_type": "parquet", "file_path": str(output_path)}
            _piece_out = OutputModel(
                message=f"Data merged successfully ({len(merged_df)} rows)",
                output_path=str(output_path),
            )
            if od is not None:
                if hasattr(_piece_out, 'run_id') and _run_id and not getattr(_piece_out, 'run_id', ''):
                    try:
                        _piece_out.run_id = _run_id
                    except Exception:
                        pass
                return od.finish_piece(
                    _piece_out, self.results_path, secrets_data, "FetchEnergyDataPiece", _stage, run_id=_run_id
                )
            if _stage is not None:
                _stage.cleanup()
            return _piece_out
        except Exception:
            err = traceback.format_exc()
            _log(self.results_path, f"[ERROR] {err}")
            if self.results_path:
                with open(Path(self.results_path) / "fetch_energy_data_error.txt", "w", encoding="utf-8") as f:
                    f.write(err)
            raise
