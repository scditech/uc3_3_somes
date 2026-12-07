import math
import os
import csv
import sys
from datetime import date, datetime, timedelta
from typing import Any
from pathlib import Path
import json

try:
    from domino.base_piece import BasePiece
except ModuleNotFoundError:
    from local_compat.base_piece import BasePiece

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

try:
    from common_somes import pv_model
    from common_somes.pv_model import ArraySpec
except ModuleNotFoundError:
    from pieces.common_somes import pv_model
    from pieces.common_somes.pv_model import ArraySpec

from .models import (
    InputModel,
    OutputModel,
    TARGET_COLUMN,
    OPEN_METEO_CSV_FIELDNAMES,
    OPEN_METEO_ARCHIVE_URL,
    OPEN_METEO_FORECAST_URL,
    OPEN_METEO_HISTORICAL_FORECAST_URL,
)

_OPEN_METEO_VARS = [
    "shortwave_radiation",
    "direct_normal_irradiance",
    "diffuse_radiation",
    "temperature_2m",
    "relative_humidity_2m",
    "wind_speed_10m",
    "wind_gusts_10m",
    "wind_direction_10m",
    "surface_pressure",
]

# The archive (ERA5) exposes fewer 15-minute-capable variables than the
# historical-forecast API, so each endpoint gets its own variable list.
_ARCHIVE_VARS = ",".join(_OPEN_METEO_VARS)
_MINUTELY_15_VARS = ",".join(_OPEN_METEO_VARS)


def _fetch_open_meteo(
    latitude: float,
    longitude: float,
    start_date: str,
    end_date: str,
    resolution: str = "15min",
    timeout: int = 90,
) -> tuple[dict[str, Any], str]:
    """Fetch weather for the period and return ``(series, resolution_used)``.

    ``15min`` uses the historical-forecast API, whose ``minutely_15`` block lines
    up with a 15-minute load profile. ``hourly`` uses the ERA5 archive, which
    reaches further back. ``auto`` tries 15-minute first and falls back.
    """
    import requests

    base = {
        "latitude": latitude,
        "longitude": longitude,
        "start_date": start_date,
        "end_date": end_date,
        "wind_speed_unit": "ms",
        "timezone": "UTC",
    }

    def _try_15min() -> tuple[dict[str, Any], int] | None:
        resp = requests.get(
            OPEN_METEO_HISTORICAL_FORECAST_URL,
            params={**base, "minutely_15": _MINUTELY_15_VARS},
            timeout=timeout,
        )
        resp.raise_for_status()
        body = resp.json()
        block = body.get("minutely_15") or {}
        if not block.get("time"):
            return None
        return block, int(body.get("utc_offset_seconds") or 0)

    def _try_hourly() -> tuple[dict[str, Any], int]:
        resp = requests.get(
            OPEN_METEO_ARCHIVE_URL,
            params={**base, "hourly": _ARCHIVE_VARS},
            timeout=timeout,
        )
        resp.raise_for_status()
        body = resp.json()
        return body.get("hourly") or {}, int(body.get("utc_offset_seconds") or 0)

    if resolution == "hourly":
        block, offset = _try_hourly()
        return {**block, "_utc_offset_seconds": offset}, "hourly"

    if resolution == "auto":
        try:
            got = _try_15min()
            if got:
                block, offset = got
                return {**block, "_utc_offset_seconds": offset}, "15min"
        except Exception:
            pass
        block, offset = _try_hourly()
        return {**block, "_utc_offset_seconds": offset}, "hourly"

    got = _try_15min()
    if not got:
        raise RuntimeError(
            "Open-Meteo returned no 15-minute data for the requested period. "
            "Use time_resolution='hourly' or 'auto' for periods the "
            "historical-forecast API does not cover."
        )
    block, offset = got
    return {**block, "_utc_offset_seconds": offset}, "15min"


def _fetch_open_meteo_forecast(
    latitude: float,
    longitude: float,
    forecast_days: int = 2,
    timeout: int = 90,
    *,
    start_date: str | None = None,
    end_date: str | None = None,
) -> dict[str, Any]:
    """Live forecast API, 15-min, UTC (planning day).

    With start_date/end_date (UTC dates) the API returns exactly that window,
    which may start in the recent past; otherwise ``forecast_days`` from today.
    """
    import requests

    params = {
        "latitude": latitude,
        "longitude": longitude,
        "minutely_15": _MINUTELY_15_VARS,
        "timezone": "UTC",
        "wind_speed_unit": "ms",
    }
    if start_date and end_date:
        params.update({"start_date": start_date, "end_date": end_date})
    else:
        params["forecast_days"] = int(forecast_days)
    resp = requests.get(OPEN_METEO_FORECAST_URL, params=params, timeout=timeout)
    resp.raise_for_status()
    body = resp.json()
    block = body.get("minutely_15") or body.get("hourly") or {}
    if not block.get("time"):
        raise RuntimeError("Open-Meteo forecast API returned no minutely_15/hourly data.")
    return {**block, "_utc_offset_seconds": 0}


def _build_records(
    series: dict[str, Any],
    lat: float,
    lon: float,
    spec: "ArraySpec",
) -> list[dict[str, Any]]:
    """Turn a raw Open-Meteo block into PVOUT training rows.

    PVOUT is produced by the physical model in ``common_somes.pv_model`` rather
    than by scaling GHI, so it carries information that the downstream model has
    to learn from several weather variables at once.
    """
    times = series.get("time", [])
    n = len(times)
    utc_offset = int(series.get("_utc_offset_seconds") or 0)

    def _col(key: str) -> list:
        return series.get(key) or [None] * n

    ghi_col = _col("shortwave_radiation")
    dni_col = _col("direct_normal_irradiance")
    dif_col = _col("diffuse_radiation")
    temp_col = _col("temperature_2m")
    rh_col = _col("relative_humidity_2m")
    ws_col = _col("wind_speed_10m")
    wg_col = _col("wind_gusts_10m")
    wd_col = _col("wind_direction_10m")
    ap_col = _col("surface_pressure")

    records = []
    for i, ts_str in enumerate(times):
        dt = datetime.fromisoformat(ts_str)
        ghi = max(0.0, ghi_col[i] or 0.0)
        temp = temp_col[i] if temp_col[i] is not None else 15.0
        wind = ws_col[i] if ws_col[i] is not None else 1.0

        result = pv_model.ac_power_kw(
            dt=dt,
            ghi=ghi,
            dni=dni_col[i],
            dif=dif_col[i],
            temp_c=float(temp),
            wind_ms=float(wind),
            lat=lat,
            lon=lon,
            spec=spec,
            utc_offset_seconds=utc_offset,
        )
        pvout = result["pvout_kw"]

        records.append({
            "datetime": dt.strftime("%Y-%m-%d %H:%M:%S"),
            "Date": dt.strftime("%d.%m.%Y"),
            "Time": dt.strftime("%H:%M"),
            "GHI": round(ghi, 2),
            "DNI": round(result["dni"], 2),
            "DIF": round(result["dif"], 2),
            "GTI": round(result["gti"], 2),
            "SE": round(result["elevation_deg"], 2),
            "SA": round(result["azimuth_deg"], 2),
            "PVOUT": round(pvout, 3),
            "TEMP": round(float(temp), 2),
            "WS": round(float(wind), 2),
            "WG": round(wg_col[i] or 0.0, 2),
            "WD": round(wd_col[i] or 0.0, 2),
            "RH": round(rh_col[i] or 0.0, 2),
            "AP": round(ap_col[i] or 0.0, 2),
            # Cell temperature, DC power and clipped power are deliberately not
            # emitted: each is a near-deterministic function of PVOUT and would
            # leak the target back into the feature set.
            # Kept for schema compatibility with the UC3.4 preprocessing chain;
            # PvoutModelFeatureSelectPiece excludes any PVOUT_UNC* column.
            "PVOUT_UNC_LOW": round(pvout * 0.92, 3),
            "PVOUT_UNC_HIGH": round(pvout * 1.08, 3),
        })
    return records


def _read_load_stamps(path: str | None, site_timezone: str | None = None):
    """Timestamps (and department ids, if present) of a load CSV or of all CSVs in a folder.

    A folder is read completely – FetchEnergyDataPiece merges every load file, so the
    period must cover all of them, not only the first file (Copilot review #2).
    Returns a DataFrame with ``datetime`` (+ ``department_id``) or None.
    """
    if not path:
        return None
    p = Path(str(path))
    # DD-23: somes_long dataset (UTC) -> load frame in site local time
    try:
        try:
            from common_somes.somes_long import read_load_frame
        except ModuleNotFoundError:
            from pieces.common_somes.somes_long import read_load_frame
        # one timezone for the planning day and the forecast (PR #4 review): the resolved site
        # timezone of this piece, else SOMES_SITE_TIMEZONE, else the reader default
        somes_long = read_load_frame(p, site_timezone=site_timezone or os.environ.get("SOMES_SITE_TIMEZONE") or None)
    except Exception:
        somes_long = None
    if somes_long is not None:
        frame = somes_long[0]
        return frame[["datetime", "department_id"]] if not frame.empty else None
    if p.is_dir():
        files = sorted(p.glob("load*.csv")) or sorted(p.glob("*.csv")) or sorted(p.glob("*.parquet"))
    else:
        files = [p] if p.is_file() else []
    if not files:
        return None
    try:
        import pandas as pd

        frames = []
        for f in files:
            if f.suffix.lower() == ".parquet":
                frame = pd.read_parquet(f)
            else:
                frame = pd.read_csv(f, sep=None, engine="python", encoding="utf-8-sig")
            frame.columns = [c.strip().lower().replace(" ", "_") for c in frame.columns]
            if "datetime" not in frame.columns:
                continue
            if "department_id" not in frame.columns:
                # same fallback as FetchEnergyDataPiece: department from the file name
                # (PR #2 review: rows without an id must not be dropped by the groupby)
                dept = f.stem.replace("load_", "") or "default"
                frame["department_id"] = dept if dept != "load" else "default"
            frames.append(frame[["datetime", "department_id"]])
        if not frames:
            return None
        out = pd.concat(frames, ignore_index=True)
        out["datetime"] = pd.to_datetime(out["datetime"], errors="coerce")
        out = out.dropna(subset=["datetime"])
        return out if not out.empty else None
    except Exception:
        return None


def _window_from_load_csv(path: str | None) -> tuple[str, str] | None:
    """Read the analysed period straight off the metered load profile.

    Weather over a different period than the load would pair January production
    with July consumption, which quietly destroys the self-consumption estimate
    the whole investment case rests on. Returns None when the file is absent or
    unreadable, leaving the explicit dates in charge.
    """
    stamps = _read_load_stamps(path)
    if stamps is None:
        return None
    return stamps["datetime"].min().strftime("%Y-%m-%d"), stamps["datetime"].max().strftime("%Y-%m-%d")


def _last_reading(path: str | None, site_timezone: str | None = None):
    """Earliest of the per-department last readings (the load forecast of each department
    starts 15 min after its own last reading, ForecastHorizonPiece). None if unreadable."""
    stamps = _read_load_stamps(path, site_timezone)
    if stamps is None:
        return None
    if "department_id" in stamps.columns:
        return stamps.groupby("department_id")["datetime"].max().min().to_pydatetime()
    return stamps["datetime"].max().to_pydatetime()


DEFAULT_SITE_TIMEZONE = "Europe/Bratislava"
PLAN_FORECAST_DAYS = 2  # planning day D and D+1 (local site days)


def _resolve_plan_day(
    plan_day: str | None,
    reference_csv: str | None,
    load_csv: str | None,
    end_date: str,
    site_timezone: str | None = None,
) -> tuple[date, str, datetime | None]:
    """DD-17: planning day = explicit run parameter, else the day after the last meter reading.

    Order: plan_day -> plan_day_reference_csv -> load_csv -> end_date (+1 day, legacy).
    Returns the day, where it came from and the last meter reading (or None). The last
    reading matters when its day is incomplete: the load forecast then starts on that
    day already, and the PV forecast has to cover it too (Copilot review #9).
    """
    last = None
    for path in (reference_csv, load_csv):
        if path:
            last = _last_reading(path, site_timezone)
            if last is not None:
                break
    if plan_day and str(plan_day).strip():
        try:
            return date.fromisoformat(str(plan_day).strip()), "plan_day", last
        except ValueError as exc:
            raise ValueError(f"ALN-001: plan_day must be YYYY-MM-DD, got {plan_day!r}") from exc
    for label, path in (("plan_day_reference_csv", reference_csv), ("load_csv", load_csv)):
        if path:
            last_here = _last_reading(path, site_timezone)
            if last_here is None:
                raise ValueError(f"ALN-001: {label} {path} is missing or has no datetime column – "
                                 "cannot derive the planning day")
            day = last_here.date()
            return day + timedelta(days=1), f"{label} (last reading {last_here:%Y-%m-%d %H:%M} + 1 day)", last_here
    return date.fromisoformat(str(end_date)) + timedelta(days=1), "end_date + 1 (legacy, no reference CSV)", None


def _site_timezone(explicit: str | None, cfg: dict | None) -> str:
    from zoneinfo import ZoneInfo

    tz = (str(explicit).strip() if explicit else "") or str(((cfg or {}).get("site") or {}).get("timezone") or "")
    tz = tz.strip() or DEFAULT_SITE_TIMEZONE
    ZoneInfo(tz)  # raises for an unknown zone
    return tz


def _records_to_local(records: list[dict[str, Any]], tz: str) -> list[dict[str, Any]]:
    """G30: records carry UTC wall-clock times; rewrite datetime/Date/Time in site local time.

    Solar geometry and PVOUT were computed on the UTC instants and are unchanged –
    only the time label moves to the time base of the load data, so downstream
    joins by timestamp pair weather and load of the same instant.

    Known limitation (Copilot review #3): on the autumn DST day the repeated local
    hour (02:00–02:45 in Europe/Bratislava) appears twice and is collapsed downstream,
    as it is for the load data in the same time base. Resolved by the move to UTC
    throughout (DD-04) together with the somes_long adapters.
    """
    from zoneinfo import ZoneInfo

    utc, local = ZoneInfo("UTC"), ZoneInfo(tz)
    out = []
    for rec in records:
        ts = datetime.strptime(rec["datetime"], "%Y-%m-%d %H:%M:%S").replace(tzinfo=utc).astimezone(local)
        out.append({**rec, "datetime": ts.strftime("%Y-%m-%d %H:%M:%S"),
                    "Date": ts.strftime("%d.%m.%Y"), "Time": ts.strftime("%H:%M")})
    return out


def _expected_steps(day: date, tz: str, step_minutes: int) -> int:
    """Number of steps in a local day (96 at 15 min; 92 / 100 on DST change days)."""
    from zoneinfo import ZoneInfo

    z = ZoneInfo(tz)
    start = datetime(day.year, day.month, day.day, tzinfo=z)
    nxt = day + timedelta(days=1)
    end = datetime(nxt.year, nxt.month, nxt.day, tzinfo=z)
    utc = ZoneInfo("UTC")  # same-zone subtraction ignores the DST offset change
    return int((end.astimezone(utc) - start.astimezone(utc)).total_seconds() // (step_minutes * 60))


def _forecast_days(plan_day: date, last_reading: datetime | None, n_days: int = PLAN_FORECAST_DAYS) -> tuple[date, date]:
    """Local days the forecast must cover: from the day of an incomplete last reading
    (the load forecast starts there) through plan_day + n_days - 1."""
    first = plan_day
    if last_reading is not None and last_reading.date() < plan_day:
        day_end = datetime.combine(last_reading.date(), datetime.min.time()) + timedelta(days=1)
        if last_reading + timedelta(minutes=15) < day_end:
            first = last_reading.date()
    return first, plan_day + timedelta(days=n_days - 1)


def _utc_date_range(first_day: date, last_day: date, tz: str) -> tuple[date, date]:
    """UTC dates covering local [first_day 00:00, last_day 24:00) – any offset (Copilot review #4)."""
    from zoneinfo import ZoneInfo

    z, utc = ZoneInfo(tz), ZoneInfo("UTC")
    start = datetime(first_day.year, first_day.month, first_day.day, tzinfo=z).astimezone(utc)
    nxt = last_day + timedelta(days=1)
    end = (datetime(nxt.year, nxt.month, nxt.day, tzinfo=z) - timedelta(minutes=1)).astimezone(utc)
    return start.date(), end.date()


def _select_plan_days(
    records: list[dict[str, Any]],
    plan_day: date,
    tz: str,
    n_days: int = PLAN_FORECAST_DAYS,
    last_reading: datetime | None = None,
) -> list[dict[str, Any]]:
    """Keep the local days the plan needs; the planning day must be complete and, when the
    last meter day is incomplete, the rest of that day as well (ALN-001)."""
    first_day, last_day = _forecast_days(plan_day, last_reading, n_days)
    wanted = set()
    d = first_day
    while d <= last_day:
        wanted.add(d.isoformat())
        d += timedelta(days=1)
    kept = [r for r in records if r["datetime"][:10] in wanted]
    stamps = sorted({r["datetime"] for r in records})
    if len(stamps) >= 2:
        step = int((datetime.fromisoformat(stamps[1]) - datetime.fromisoformat(stamps[0])).total_seconds() // 60)
    else:
        step = 15
    step = max(step, 1)
    found = sorted({r["datetime"][:10] for r in records})
    found_txt = f"{found[0]} .. {found[-1]}" if found else "-"
    day_rows = [r for r in kept if r["datetime"][:10] == plan_day.isoformat()]
    expected = _expected_steps(plan_day, tz, step)
    if len(day_rows) < expected:
        raise ValueError(
            f"ALN-001: weather forecast for planning day {plan_day.isoformat()} is incomplete "
            f"({len(day_rows)} of {expected} steps at {step} min, local {tz}); days in the forecast: {found_txt}"
        )
    if first_day < plan_day and last_reading is not None:
        after = last_reading.strftime("%Y-%m-%d %H:%M:%S")
        rest = [r for r in kept if r["datetime"][:10] == first_day.isoformat() and r["datetime"] > after]
        day_end = datetime.combine(first_day, datetime.min.time()) + timedelta(days=1)
        need = int((day_end - last_reading).total_seconds() // (step * 60))
        need = need - 1 if (day_end - last_reading).total_seconds() % (step * 60) == 0 else need
        if len(rest) < need:
            raise ValueError(
                f"ALN-001: weather forecast misses the rest of the last meter day {first_day.isoformat()} "
                f"after {last_reading:%H:%M} ({len(rest)} of {need} steps); days in the forecast: {found_txt}"
            )
    return kept


class OpenMeteoPVDataPiece(BasePiece):
    def piece_function(self, input_data: InputModel, secrets_data=None):
        try:
            from common import onedata_io as od
        except ModuleNotFoundError:
            try:
                from pieces.common import onedata_io as od
            except ModuleNotFoundError:
                od = None
        stage = None
        if od is not None:
            try:
                input_data, stage = od.stage_inputs(input_data, secrets_data)
            except Exception as exc:  # noqa: BLE001
                self.logger.warning("OneData stage skipped: %s", exc)

        payload = input_data.to_payload_dict()
        extra = getattr(input_data, "model_extra", None) or {}
        if not payload.get("output_format"):
            for key in (
                "output_format",
                "outputFormat",
                "Output format",
                "Output Format",
                "export_format",
                "file_format",
            ):
                val = extra.get(key)
                if val is not None and str(val).strip() != "":
                    payload["output_format"] = val
                    break
        self.logger.info("Running Open-Meteo PV Data.")

        try:
            repo_root = Path(__file__).resolve().parents[2]
            if str(repo_root) not in sys.path:
                sys.path.insert(0, str(repo_root))
            from pieces.common_somes.scenario_site import (
                apply_scenario_site_to_mapping,
                load_scenario_yaml,
            )

            cfg = load_scenario_yaml(payload.get("scenario_yaml"))
            if cfg:
                payload = apply_scenario_site_to_mapping(payload, cfg)
                self.logger.info(
                    "Applied site/PV from scenario_yaml: lat=%s lon=%s kwp=%s tilt=%s",
                    payload.get("latitude"),
                    payload.get("longitude"),
                    payload.get("pvout_peak_kw"),
                    payload.get("panel_tilt"),
                )

            output_mode = str(payload.get("output_mode", "batch_sample")).strip().lower()
            if output_mode not in {"batch_sample", "realtime_stream"}:
                raise ValueError("output_mode must be `batch_sample` or `realtime_stream`.")

            output_format = str(payload.get("output_format", "json")).strip().lower()
            if output_format not in {"json", "csv"}:
                raise ValueError("output_format must be `json` or `csv`.")

            # to_payload_dict() drops unset fields, so indexing it raises for any
            # field the caller left on its default. Read through the validated
            # model, which always carries one.
            def _field(name: str):
                return payload.get(name, getattr(input_data, name, None))

            latitude = float(_field("latitude"))
            longitude = float(_field("longitude"))
            start_date = str(_field("start_date"))
            end_date = str(_field("end_date"))

            window = _window_from_load_csv(_field("load_csv"))
            if window:
                start_date, end_date = window
                self.logger.info(
                    "Weather window taken from the load profile: %s .. %s",
                    start_date,
                    end_date,
                )
            pvout_peak_kw = float(_field("pvout_peak_kw") or 5.2)
            panel_tilt = float(_field("panel_tilt") or 30.0)

            resolution = str(_field("time_resolution") or "15min").strip().lower()
            if resolution not in {"15min", "hourly", "auto"}:
                raise ValueError("time_resolution must be `15min`, `hourly` or `auto`.")

            spec = pv_model.array_spec_from_scenario(
                cfg or {}, installed_kwp=pvout_peak_kw, tilt_deg=panel_tilt
            )

            self.logger.info(
                "Fetching Open-Meteo data for lat=%.4f lon=%.4f from %s to %s at %s",
                latitude,
                longitude,
                start_date,
                end_date,
                resolution,
            )
            series, resolution_used = _fetch_open_meteo(
                latitude, longitude, start_date, end_date, resolution
            )
            self.logger.info("Open-Meteo returned %s resolution.", resolution_used)
            self.logger.info("PV array model: %s", spec.describe())

            records = _build_records(series, latitude, longitude, spec)
            self.logger.info("Built %d records from API response.", len(records))

            if not records:
                self.logger.warning("No records returned for the requested date range.")
                if stage is not None:
                    stage.cleanup()
                return OutputModel(file_path=None)

            file_suffix = "stream" if output_mode == "realtime_stream" else "batch"
            file_name = f"open_meteo_{file_suffix}.{output_format}"
            file_path = str(Path(self.results_path) / file_name)

            if output_format == "json":
                with open(file_path, "w", encoding="utf-8") as f:
                    f.write(json.dumps(records, indent=4))
            else:
                with open(file_path, "w", encoding="utf-8", newline="") as csvfile:
                    writer = csv.DictWriter(
                        csvfile,
                        fieldnames=OPEN_METEO_CSV_FIELDNAMES,
                        delimiter=";",
                        extrasaction="ignore",
                    )
                    writer.writeheader()
                    writer.writerows(records)

            self.logger.info("Open-Meteo dataset saved to %s", file_path)
            self.display_result = {"file_type": "csv", "file_path": file_path}

            # DD-17 / G21: the D+1 PV forecast is made for the planning day – the day after
            # the last meter reading or an explicit plan_day – not for end_date + 1.
            # G30: weather is fetched in UTC and the file is written in site local time,
            # the time base of the load forecast it is joined with.
            site_tz = _site_timezone(_field("site_timezone"), cfg)
            plan_day, plan_day_source, last_reading = _resolve_plan_day(
                _field("plan_day"), _field("plan_day_reference_csv"), _field("load_csv"), end_date,
                site_timezone=site_tz,
            )
            if plan_day_source.startswith("end_date"):
                self.logger.warning("Planning day %s taken from end_date + 1 – set plan_day or "
                                    "plan_day_reference_csv (DD-17)", plan_day)
            first_day, last_day = _forecast_days(plan_day, last_reading)
            utc_start, utc_end = _utc_date_range(first_day, last_day, site_tz)
            if utc_end >= date.today():
                forecast_series = _fetch_open_meteo_forecast(
                    latitude, longitude, start_date=utc_start.isoformat(), end_date=utc_end.isoformat()
                )
                forecast_api = "forecast"
            else:
                forecast_series, _ = _fetch_open_meteo(
                    latitude, longitude, utc_start.isoformat(), utc_end.isoformat(), resolution
                )
                forecast_api = "historical-forecast"
            forecast_records = _select_plan_days(
                _records_to_local(_build_records(forecast_series, latitude, longitude, spec), site_tz),
                plan_day,
                site_tz,
                last_reading=last_reading,
            )
            forecast_file_path = str(Path(self.results_path) / f"open_meteo_forecast.{output_format}")
            if output_format == "json":
                Path(forecast_file_path).write_text(json.dumps(forecast_records, indent=4), encoding="utf-8")
            else:
                with open(forecast_file_path, "w", encoding="utf-8", newline="") as csvfile:
                    writer = csv.DictWriter(
                        csvfile,
                        fieldnames=OPEN_METEO_CSV_FIELDNAMES,
                        delimiter=";",
                        extrasaction="ignore",
                    )
                    writer.writeheader()
                    writer.writerows(forecast_records)
            plan_info = {
                "plan_day": plan_day.isoformat(),
                "plan_day_source": plan_day_source,
                "last_meter_reading": last_reading.strftime("%Y-%m-%d %H:%M:%S") if last_reading else None,
                "forecast_local_days": [first_day.isoformat(), last_day.isoformat()],
                "site_timezone": site_tz,
                "forecast_time_base": "site local time (fetched in UTC, G30)",
                "forecast_api": forecast_api,
                "fetched_utc_dates": [utc_start.isoformat(), utc_end.isoformat()],
                "rows": len(forecast_records),
            }
            Path(self.results_path, "plan_day.json").write_text(json.dumps(plan_info, indent=2), encoding="utf-8")
            self.logger.info("Open-Meteo forecast for planning day %s (%s), %d rows, local time %s",
                             plan_day, plan_day_source, len(forecast_records), site_tz)

            out = OutputModel(
                file_path=file_path,
                forecast_file_path=forecast_file_path,
                target_column=TARGET_COLUMN,
            )
            if od is not None:
                # Mirror to OneData so the next piece (own K8s pod) can stage the CSV.
                run_id = od.resolve_run_id(input_data, secrets_data, generate=False)
                return od.finish_piece(
                    out, self.results_path, secrets_data, "OpenMeteoPVDataPiece", stage, run_id=run_id
                )
            if stage is not None:
                stage.cleanup()
            return out
        except Exception:
            if stage is not None:
                try:
                    stage.cleanup()
                except Exception:
                    pass
            self.logger.exception(
                "Open-Meteo PV Data failed. input_payload=%s", payload
            )
            raise
