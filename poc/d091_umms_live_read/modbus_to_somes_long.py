#!/usr/bin/env python3
"""
SOM.11 / D-091 PoC: konvertor denneho modbus logu (ModbusDataEH<datum>.txt, priestor
UMMS, raw/RPI1/Modbus) na format somes_long (DD-23, SOM-DD v1.0, kap. 5.1).

UCEL TOHTO POC (D-091): dokazat, ze SoMES (FetchEnergyDataPiece / somes_long adapter)
cita ZIVE, PRIEBEZNE PRIBUDAJUCE data z priestoru UMMS -- teda ze opakovany beh nad
tym istym datasetom vidi NOVE riadky / posunuty rozsah casu.

Vstupny format (overene 17. 12. 2026, ukazka riadku z ModbusDataEH2026-12-17.txt):
  "2026-12-17 00:00:00.068 483.609 1084.0 464.0 ... 21.8"
  -> timestamp (miestny cas, sekundova perioda, 3 desatinne miesta milisekund)
     + presne 28 ciselnych hodnot, BEZ HLAVICKY.

MAPOVANIE 28 STLPCOV (podla mailu J. Kurcza, 11. 12. 2026, 13:12 -- poradie stlpcov
v jeho popise RPI1 modbus logu): nazvy a jednotky pochadzaju priamo z jeho popisu,
NEOVERENE vlastnym meranim/porovnanim so skutocnym zapojenim -- len z hodnot v logu
(SOC_aku v rozsahu 0-100, T_acu v rozumnom rozsahu C) vyzera mapovanie konzistentne,
ale pred produkcnym pouzitim este potvrdit so Stanom/p. Kurczom. Quantity a jednotky
su informativne (pre citatelnost), FetchEnergyDataPiece/load_frame_from_somes_long
cita len "quantity" pole z DD-23 (konzumne quantities), nie volne jednotky -- preto
nizsie COLUMN_QUANTITY mapuje na jednu z quantity hodnot, co akceptuje adapter.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

SITE_TZ = "Europe/Bratislava"
INTERVAL_S = 900  # 15 min, podla DD-23
N_COLUMNS = 28
SOURCE_ID = "umms_modbus_rpi1"

# Poradie a mena podla mailu J. Kurcza (11. 12. 2026) -- popis RPI1 modbus logu.
COLUMN_NAMES = [
    "Pine",          # [W] celkovy vykon inych nemeranych spotrebicov
    "P_RH2_L1",      # [W] vykon rozvadzaca RH2 faza 1
    "P_RH2_L2",      # [W] vykon rozvadzaca RH2 faza 2
    "P_RH2_L3",      # [W] vykon rozvadzaca RH2 faza 3
    "P_RH2",         # [W] celkovy vykon rozvadzaca RH2
    "P_TC_L1",       # [W] vykon tepelneho hospodarstva faza 1
    "P_TC_L2",       # [W] vykon tepelneho hospodarstva faza 2
    "P_TC_L3",       # [W] vykon tepelneho hospodarstva faza 3
    "P_TC",          # [W] celkovy vykon tepelneho hospodarstva
    "P_Hybrid_L1",   # [W] vykon dodavky hybridnej FVE faza 1
    "P_Hybrid_L2",   # [W] vykon dodavky hybridnej FVE faza 2
    "P_Hybrid_L3",   # [W] vykon dodavky hybridnej FVE faza 3
    "P_Hybrid",      # [W] celkovy vykon dodavky hybridnej FVE
    "P_ThinFilm_L1", # [W] vykon dodavky tenkovrstvovej FVE faza 1
    "P_ThinFilm_L2", # [W] vykon dodavky tenkovrstvovej FVE faza 2
    "P_ThinFilm_L3", # [W] vykon dodavky tenkovrstvovej FVE faza 3
    "P_ThinFilm",    # [W] celkovy vykon dodavky tenkovrstvovej FVE
    "P_Mono_L1",     # [W] vykon dodavky monokrystalickej FVE faza 1
    "P_Mono_L2",     # [W] vykon dodavky monokrystalickej FVE faza 2
    "P_Mono_L3",     # [W] vykon dodavky monokrystalickej FVE faza 3
    "P_Mono",        # [W] celkovy vykon dodavky monokrystalickej FVE
    "P_Poly1",       # [W] vykon polykrystalickej FVE pole 1
    "P_Poly2",       # [W] vykon polykrystalickej FVE pole 2
    "P_Poly3",       # [W] vykon polykrystalickej FVE pole 3
    "P_Poly",        # [W] celkovy vykon polykrystalickej FVE
    "P_acu",         # [W] vykon akumulatorov
    "SOC_aku",       # [%] stav nabitia akumulatorov
    "T_acu",         # [C] teplota akumulatorov
]
assert len(COLUMN_NAMES) == N_COLUMNS

# quantity pole, ktore prijme FetchEnergyDataPiece/load_frame_from_somes_long (DD-23).
# Vykonove [W] serie -> "load_kw" (watch-only, hodnoty su W nie kW -- neprepocitane).
# SOC_aku a T_acu nie su vykon/spotreba -- quantity "load_kw" je tu technicky nespravne
# meno, pouzite len aby ich adapter prijal; nepouzivat na nic ine nez D-091 dokaz.
COLUMN_QUANTITY = {name: "load_kw" for name in COLUMN_NAMES}


def parse_modbus_log(path: Path) -> pd.DataFrame:
    """Nacita denny modbus log (timestamp + N_COLUMNS hodnot na riadok, bez hlavicky)."""
    names = ["date", "time"] + COLUMN_NAMES
    df = pd.read_csv(
        path, sep=r"\s+", header=None, names=names,
        usecols=range(len(names)), engine="python", on_bad_lines="skip",
        dtype=str,
    )
    ts = pd.to_datetime(df["date"] + " " + df["time"], format="%Y-%m-%d %H:%M:%S.%f", errors="coerce")
    values = df[COLUMN_NAMES].apply(pd.to_numeric, errors="coerce")
    values.index = ts
    values = values[values.index.notna()].sort_index()
    return values


def resample_15min(values: pd.DataFrame) -> pd.DataFrame:
    """Priemer za 15 min interval (lokalny cas), s n_samples pre kvalitu."""
    grouped = values.resample(f"{INTERVAL_S}s", label="left", closed="left")
    out = grouped.mean()
    out["n_samples"] = grouped.size()
    return out


def to_somes_long(resampled: pd.DataFrame) -> pd.DataFrame:
    """Kazdy pomenovany stlpec (COLUMN_NAMES) -> samostatna seria v somes_long tvare."""
    local = resampled.index.tz_localize(SITE_TZ, nonexistent="NaT", ambiguous="raise")
    utc = local.tz_convert("UTC")
    col_names = [c for c in resampled.columns if c != "n_samples"]

    rows = []
    for col in col_names:
        value = resampled[col]
        flag = pd.Series("ok", index=value.index)
        flag[value.isna()] = "missing"
        rows.append(pd.DataFrame({
            "datetime": utc, "source_id": SOURCE_ID, "series_id": col,
            "quantity": COLUMN_QUANTITY[col], "value": value.values, "quality_flag": flag.values,
        }))
    return pd.concat(rows, ignore_index=True).sort_values(["series_id", "datetime"]).reset_index(drop=True)


def write_somes_long(long_df: pd.DataFrame, out_dir: Path, dataset_name: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    long_df.to_csv(out_dir / "somes_long.csv", index=False)
    try:
        long_df.to_parquet(out_dir / "somes_long.parquet", index=False)
    except ImportError:
        print("[WARN] pyarrow chyba, parquet sa nezapisal (csv staci pre PoC)", file=sys.stderr)
    manifest = {
        "dataset": dataset_name,
        "version": "poc",
        "note": (
            "SOM.11/D-091 PoC: mapovanie 28 stlpcov podla mailu J. Kurcza (11. 12. 2026), "
            "NEOVERENE priamym porovnanim so Stanom/p. Kurczom -- len z rozsahu hodnot "
            "v logu (SOC_aku 0-100, T_acu rozumne C) vyzera konzistentne. Vsetky serie maju "
            "quantity 'load_kw' len technicky (aby ich adapter prijal ako consumer load) -- "
            "SOC_aku a T_acu NIE su vykon/spotreba, toto oznacenie je zamerne nespravne a "
            "slici len na dokaz zivosti dat (D-091), nie ako produkcny dataset."
        ),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--file", type=Path, required=True, help="cesta k ModbusDataEH<datum>.txt")
    ap.add_argument("--out", type=Path, default=Path("somes_long_poc"), help="vystupny priecinok")
    args = ap.parse_args(argv)

    values = parse_modbus_log(args.file)
    print(f"Nacitanych {len(values)} sekundovych vzoriek, {values.index.min()} .. {values.index.max()}")
    resampled = resample_15min(values)
    print(f"Prevzorkovane na {INTERVAL_S}s: {len(resampled)} intervalov")

    long_df = to_somes_long(resampled)
    write_somes_long(long_df, args.out, "SOM11_PoC_live")
    print(f"-> {args.out}/somes_long.{{csv,parquet}}  ({len(long_df)} riadkov, "
          f"{long_df['series_id'].nunique()} serii)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
