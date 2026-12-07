"""Reader for the canonical measurement contract somes_long (SOM-DD DD-23, 5.1).

somes_long: one row per (interval, series, quantity) –
    datetime (UTC, start of the 15-min interval), source_id, series_id, quantity, value, quality_flag

A derived reference dataset (e.g. onedata:///SCDI/UC3.3_SOMES/reference/UMMS_SAV_ref_v1.0/) is a
folder with ``somes_long.parquet`` and/or ``somes_long.csv`` and ``manifest.json``.

R1 pieces still work in the site local time base with the load frame
``datetime, department_id, load_kw``; ``load_frame_from_somes_long`` converts the batch
dataset to that frame so FetchEnergyDataPiece, PredictPiece and OpenMeteoPVDataPiece can read
the reference dataset directly (first step of the source adapters, SOM.12/13).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

ADAPTER_NAME = "somes_long_reader"
ADAPTER_VERSION = "0.1.0"
SOMES_LONG_COLUMNS = ["datetime", "source_id", "series_id", "quantity", "value", "quality_flag"]
DEFAULT_SITE_TIMEZONE = "Europe/Bratislava"
# Site-total series that are the sum of the consumer series and must not be counted again.
# IMMS SAS dataset: areal = RH2 − Monokrystal − ThinFilm − Dodavka_hybrid_FVE (manifest series_definitions).
DEFAULT_EXCLUDED_LOAD_SERIES = ("areal",)


def _has_columns(path: Path) -> bool:
    try:
        if path.suffix.lower() == ".parquet":
            import pyarrow.parquet as pq

            names = pq.read_schema(path).names
        else:
            names = list(pd.read_csv(path, nrows=0).columns)
    except Exception:
        return False
    return all(c in names for c in SOMES_LONG_COLUMNS)


def resolve_somes_long_file(path: str | Path | None) -> Path | None:
    """The somes_long file behind ``path`` (dataset folder or file), or None if it is not somes_long."""
    if not path:
        return None
    p = Path(str(path))
    if p.is_dir():
        for name in ("somes_long.parquet", "somes_long.csv"):
            if (p / name).is_file():
                return p / name
        return None
    if p.is_file() and p.suffix.lower() in (".parquet", ".csv") and _has_columns(p):
        return p
    return None


def read_somes_long(path: str | Path) -> pd.DataFrame:
    """Read a somes_long file; ``datetime`` becomes tz-aware UTC."""
    p = Path(str(path))
    df = pd.read_parquet(p) if p.suffix.lower() == ".parquet" else pd.read_csv(p)
    missing = [c for c in SOMES_LONG_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"{p.name}: not somes_long, missing columns {missing}")
    dt = pd.to_datetime(df["datetime"], utc=True, errors="coerce")
    if dt.isna().any():
        raise ValueError(f"{p.name}: {int(dt.isna().sum())} unparsable timestamps")
    df = df.assign(datetime=dt)
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    return df


def dataset_manifest(path: str | Path) -> dict[str, Any]:
    """manifest.json next to the somes_long file (dataset id, version), {} if absent."""
    p = Path(str(path))
    m = (p if p.is_dir() else p.parent) / "manifest.json"
    try:
        return json.loads(m.read_text(encoding="utf-8")) if m.is_file() else {}
    except (OSError, json.JSONDecodeError):
        return {}


def load_frame_from_somes_long(
    df: pd.DataFrame,
    *,
    site_timezone: str | None = None,
    consumers: list[str] | None = None,
    exclude: tuple[str, ...] = DEFAULT_EXCLUDED_LOAD_SERIES,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """somes_long -> ``datetime`` (site local time, naive), ``department_id``, ``load_kw``.

    * quantity ``load_kw`` only; series = ``consumers`` if given, else all load series
      except the site totals in ``exclude``;
    * rows without a value (quality_flag missing / frozen) are dropped and counted –
      never filled with 0 kW (DD-04);
    * UTC -> site local time (R1 time base of the load data); the repeated hour of the
      autumn DST change is kept once (reported).
    """
    tz = site_timezone or DEFAULT_SITE_TIMEZONE
    load = df[df["quantity"] == "load_kw"]
    available = sorted(load["series_id"].astype(str).unique())
    if consumers:
        chosen = [c for c in consumers if c in available]
        unknown = [c for c in consumers if c not in available]
        if unknown:
            raise ValueError(f"somes_long: consumers not in the dataset: {unknown}; available: {available}")
    else:
        chosen = [s for s in available if s not in exclude]
        if not chosen:
            # PR #4 review: a dataset with only the site total must not be counted as consumers
            raise ValueError(
                f"somes_long: no consumer load series – only site totals {available} "
                f"(excluded: {list(exclude)}); pass consumers explicitly to use them"
            )
    load = load[load["series_id"].astype(str).isin(chosen)]
    n_all = len(load)
    flags = load["quality_flag"].astype(str).value_counts().to_dict()
    load = load[load["value"].notna()]
    local = load["datetime"].dt.tz_convert(tz).dt.tz_localize(None)
    frame = pd.DataFrame({
        "datetime": local.to_numpy(),
        "department_id": load["series_id"].astype(str).to_numpy(),
        "load_kw": load["value"].astype(float).to_numpy(),
    })
    before = len(frame)
    frame = frame.drop_duplicates(subset=["department_id", "datetime"], keep="first")
    frame = frame.sort_values(["department_id", "datetime"]).reset_index(drop=True)
    report = {
        "adapter": f"{ADAPTER_NAME} {ADAPTER_VERSION}",
        "site_timezone": tz,
        "series_available": available,
        "series_used": chosen,
        "rows_in": int(n_all),
        "rows_without_value_dropped": int(n_all - before),
        "dst_repeated_hour_dropped": int(before - len(frame)),
        "quality_flags": {str(k): int(v) for k, v in flags.items()},
        "period_local": [str(frame["datetime"].min()), str(frame["datetime"].max())] if len(frame) else [],
    }
    return frame, report


def read_load_frame(
    path: str | Path,
    *,
    site_timezone: str | None = None,
    consumers: list[str] | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]] | None:
    """Load frame from a somes_long dataset/file, or None when ``path`` is not somes_long."""
    f = resolve_somes_long_file(path)
    if f is None:
        return None
    frame, report = load_frame_from_somes_long(read_somes_long(f), site_timezone=site_timezone, consumers=consumers)
    man = dataset_manifest(f)
    report["source_file"] = str(f)
    if man:
        report["dataset"] = man.get("dataset")
        report["dataset_version"] = man.get("version")
    return frame, report
