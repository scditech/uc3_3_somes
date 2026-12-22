"""D-091 – lokálny zber RPI1/Modbus. Technické mapovanie PoC iba na overenie prírastkov."""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from collections import Counter
from io import BytesIO
from pathlib import Path

import pandas as pd

from .somes_long import DEFAULT_SITE_TIMEZONE, SOMES_LONG_COLUMNS

SOURCE = "onedata:///UMMS/raw/RPI1/Modbus"
DAILY = re.compile(r"ModbusDataEH\d{4}-\d{2}-\d{2}\.txt")
STEP = pd.Timedelta(minutes=15)
KEY = ["series_id", "datetime"]

# Poradie podľa opisu dátového zdroja, prevzaté z konvertora D-091.
COLUMN_NAMES = [
    "Pine",
    "P_RH2_L1",
    "P_RH2_L2",
    "P_RH2_L3",
    "P_RH2",
    "P_TC_L1",
    "P_TC_L2",
    "P_TC_L3",
    "P_TC",
    "P_Hybrid_L1",
    "P_Hybrid_L2",
    "P_Hybrid_L3",
    "P_Hybrid",
    "P_ThinFilm_L1",
    "P_ThinFilm_L2",
    "P_ThinFilm_L3",
    "P_ThinFilm",
    "P_Mono_L1",
    "P_Mono_L2",
    "P_Mono_L3",
    "P_Mono",
    "P_Poly1",
    "P_Poly2",
    "P_Poly3",
    "P_Poly",
    "P_acu",
    "SOC_aku",
    "T_acu",
]


def load_state(path: Path) -> dict:
    if not path.exists():
        return {"last_file": None, "file_sizes": {}, "watermark": None}
    return json.loads(path.read_text(encoding="utf-8"))


def save_state(path: Path, state: dict) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def list_new_files(fs, base_path, state) -> list[tuple[str, int]]:
    """Všetky zmeny vrátane starších dní. Watermark nesmie odrezať oneskorené dáta."""
    changed = []
    for entry in fs.ls(base_path, detail=True):
        path = entry["name"]
        name = Path(path).name
        if entry["type"] == "file" and DAILY.fullmatch(name):
            size = int(entry["size"])
            if state["file_sizes"].get(name) != size:
                changed.append((path, size))
    return sorted(changed)


LOCAL_STAMP = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2} [0-9]{2}:[0-9]{2}:[0-9]{2}(?:\.[0-9]{1,9})?")


def _daily_frame(file, info=None):
    if isinstance(file, (str, Path)):
        with open(file, "rb") as stream:
            return _daily_frame(stream, info)
    if info is None:
        info = {}
    widths = Counter()
    rows = []
    lines = []
    problems = []
    info.update(rows=0, columns=widths, problems=problems, category="columns")
    for n, line in enumerate(file, 1):
        info["rows"] = n
        if isinstance(line, bytes):
            line = line.decode("utf-8-sig", errors="replace")
        fields = line.split()
        widths[len(fields)] += 1
        # Do diagnostiky nesmie preniknúť voľný text ani posunutý stĺpec merania.
        stamp = " ".join(fields[:2])
        safe = stamp if LOCAL_STAMP.fullmatch(stamp) else None
        if len(fields) != len(COLUMN_NAMES) + 2:
            problems.append({"line": n, "timestamp": safe, "category": "columns"})
        else:
            lines.append(n)
            rows.append([safe, *fields[2:]])
    if not info["rows"]:
        raise ValueError("Prázdny súbor.")
    raw = pd.DataFrame(rows, columns=["stamp", *COLUMN_NAMES], index=lines)
    del rows, lines
    labels = raw.pop("stamp")
    stamp = pd.to_datetime(labels, format="ISO8601", errors="coerce")
    for n in stamp.index[stamp.isna()]:
        problems.append({"line": n, "timestamp": labels[n], "category": "timestamp"})
    if problems:
        info["category"] = problems[0]["category"]
        if len(problems) * 100 > info["rows"]:
            raise ValueError("Viac ako 1 % chybných riadkov.")

    stamp = stamp.dropna()
    info["category"] = "dst"
    local = pd.DatetimeIndex(stamp)
    summer = local.tz_localize(DEFAULT_SITE_TIMEZONE, ambiguous=True, nonexistent="NaT")
    winter = local.tz_localize(DEFAULT_SITE_TIMEZONE, ambiguous=False, nonexistent="NaT")
    repeated = (summer != winter) & ~summer.isna()
    # Len návrat v opakovanej hodine oddeľuje CEST od CET.
    in_fold = pd.Series(repeated, index=stamp.index)
    rollback = stamp.diff().lt(pd.Timedelta(0)) & in_fold & in_fold.shift(fill_value=False)
    invalid = summer.isna()
    if repeated.any() and rollback.sum() != 1:
        invalid |= repeated
    if invalid.any():
        for n in stamp.index[invalid]:
            problems.append({"line": n, "timestamp": stamp[n].isoformat(), "category": "dst"})
        raise ValueError("Neexistujúci čas alebo neurčiteľný prechod CEST/CET.")
    utc = local.tz_localize(DEFAULT_SITE_TIMEZONE, ambiguous=~rollback.cummax().to_numpy()).tz_convert("UTC")
    info["category"] = problems[0]["category"] if problems else "other"
    values = raw.loc[stamp.index].apply(pd.to_numeric, errors="coerce")
    values.index = utc
    values = values[~values.index.duplicated(keep="last")]
    means = values.groupby(values.index.floor(STEP)).mean()
    long = means.rename_axis("datetime").reset_index().melt(
        id_vars="datetime", var_name="series_id", value_name="value"
    )
    long["source_id"] = "umms_modbus_rpi1"
    long["quantity"] = "load_kw"
    long["quality_flag"] = long.value.isna().map({True: "missing", False: "ok"})
    return long[SOMES_LONG_COLUMNS]


def convert_to_somes_long(files) -> pd.DataFrame:
    """Denné súbory (cesty alebo prúdy), každý pokrýva vlastný miestny deň."""
    return _combine([_daily_frame(file) for file in files])


def _combine(frames):
    if not frames:
        return pd.DataFrame(columns=SOMES_LONG_COLUMNS)
    return pd.concat(frames, ignore_index=True).sort_values(KEY, ignore_index=True)


def merge_into_dataset(existing, new) -> pd.DataFrame:
    """Čerstvý priemer nahradí aj rozpracovanú štvrťhodinu."""
    if existing.empty:
        combined = new
    elif new.empty:
        combined = existing
    else:
        combined = pd.concat([existing, new], ignore_index=True)
    return combined.drop_duplicates(KEY, keep="last").sort_values(KEY, ignore_index=True)


def _gaps(data):
    times = data.datetime.drop_duplicates().sort_values()
    return [
        {"start": (a + STEP).isoformat(), "end_exclusive": b.isoformat(),
         "intervals": int((b - a) // STEP - 1)}
        for a, b in zip(times, times.iloc[1:]) if b - a > STEP
    ]


def _read_days(fs, changed, diagnose=False):
    frames, issues, sizes = [], [], {}
    unreadable = 0
    for path, size in changed:
        name = Path(path).name
        info = {}
        try:
            content = fs.cat_file(path)
            if len(content) != size:
                raise IOError("Veľkosť sa počas čítania zmenila.")
            frame = _daily_frame(BytesIO(content), info)
        except Exception as exc:
            error = type(exc).__name__
            if not info:
                unreadable += 1
        else:
            if not diagnose:
                frames.append(frame)
            sizes[name] = size
            if not info["problems"]:
                continue
            error = None
        issue = {"file": name, "category": info.get("category", "other"),
                 "error": error, "bad_rows": len(info.get("problems", []))}
        issues.append(issue)
        if diagnose:
            print(json.dumps({**issue, **info}, ensure_ascii=False), flush=True)
    if changed and unreadable == len(changed) and not diagnose:
        raise IOError("Nepodarilo sa prečítať žiadny súbor.")
    return frames, issues, sizes


def poll_once(fs, base_path, out: Path) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    dataset = out / "somes_long.parquet"
    checkpoint = out / "state.json"
    state = load_state(checkpoint)
    if state["watermark"] and not dataset.exists():
        raise FileNotFoundError("K uloženému stavu chýba dataset.")
    changed = list_new_files(fs, base_path, state)
    if not changed:
        return {"changed": 0, "added_intervals": 0}

    frames, issues, accepted = _read_days(fs, changed)
    new = _combine(frames)
    existing = pd.read_parquet(dataset) if dataset.exists() else pd.DataFrame(columns=SOMES_LONG_COLUMNS)
    merged = merge_into_dataset(existing, new)
    if not new.empty:
        tmp = dataset.with_suffix(".parquet.tmp")
        merged.to_parquet(tmp, index=False)
        tmp.replace(dataset)
        save_state(out / "manifest.json", {
            "dataset": "D091_RPI1", "version": "poc",
            "note": "Len test prírastkov. Všetky série majú technické load_kw vrátane SOC a teploty. Výkony ostávajú vo W.",
        })
        state["watermark"] = merged.datetime.max().isoformat()
    sizes = state["file_sizes"]
    for issue in issues:
        sizes.pop(issue["file"], None)
    sizes.update(accepted)
    state["last_file"] = max(sizes, default=None)
    report = {"changed": len(changed), "added_intervals": merged.datetime.nunique() - existing.datetime.nunique(),
              "gaps": _gaps(merged)}
    if issues:
        report["issues"] = issues
    save_state(out / "report.json", report)
    # Stav potvrdíme až po dátach. Opakovanie po prerušení je idempotentné.
    save_state(checkpoint, state)
    return report


def _source():
    from pieces.common import onedata_io as od

    if not od.configure_onedata({"onedata_token": os.environ.get("ONEDATA_TOKEN"),
                                 "onedata_output_dir": "local"}):
        raise ValueError("Chýba konfigurácia OneData.")
    return od._fs(SOURCE)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--once", action="store_true")
    mode.add_argument("--watch", action="store_true")
    mode.add_argument("--diagnose", action="store_true", help="Preveriť všetky dni bez zápisu.")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--poll-seconds", type=int, default=300)
    args = parser.parse_args(argv)
    if not args.diagnose and args.out is None:
        parser.error("Chýba --out.")
    if args.poll_seconds <= 0:
        parser.error("Interval musí byť kladný.")
    while True:
        try:
            if args.diagnose:
                fs, base = _source()
                _read_days(fs, list_new_files(fs, base, {"file_sizes": {}}), diagnose=True)
                return 0
            report = poll_once(*_source(), args.out)
            for issue in report.get("issues", []):
                print(json.dumps(issue), flush=True)
            print(f"Zmenené súbory: {report['changed']}, nové intervaly: {report['added_intervals']}", flush=True)
        except Exception as exc:
            # Správy klienta a parsera môžu obsahovať citlivé údaje.
            print(f"Zber zlyhal ({type(exc).__name__}).", file=sys.stderr)
            if not args.watch:
                return 1
        if args.once:
            return 0
        time.sleep(args.poll_seconds)


if __name__ == "__main__":
    sys.exit(main())
