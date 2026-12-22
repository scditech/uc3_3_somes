"""D-091 PoC – jeden beh: zber prírastkov RPI1/Modbus a FetchEnergyDataPiece.

Zodpovedá jednému plánovanému behu SoMES (bez rozhodnutia, ako sa bude spúšťať).
Výstupy ostávajú lokálne (onedata_output_dir=local), do OneData sa nič nezapisuje.
Vypisuje len počty a časy, nie namerané hodnoty.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from datetime import datetime, timezone
from pathlib import Path


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Adresár pre dataset, stav a výstupy behov.")
    args = parser.parse_args(argv)

    from pieces.common_somes import umms_live
    from pieces.FetchEnergyDataPiece.models import InputModel
    from pieces.FetchEnergyDataPiece.piece import FetchEnergyDataPiece

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    live_dir = args.data / "live"
    run_dir = args.data / "runs" / run_id / "FetchEnergyDataPiece"
    run_dir.mkdir(parents=True, exist_ok=True)
    print(f"Beh {run_id}", flush=True)

    started = time.time()
    code = umms_live.main(["--once", "--out", str(live_dir)])
    poll_s = time.time() - started
    if code != 0:
        print("Zber zlyhal, Fetch sa nespúšťa.", file=sys.stderr)
        return code

    logging.disable(logging.CRITICAL)
    started = time.time()
    piece = FetchEnergyDataPiece.__new__(FetchEnergyDataPiece)
    piece.results_path = str(run_dir)
    try:
        piece.piece_function(
            InputModel(load_csv=str(live_dir), prices_csv=str(run_dir / "prices_missing.csv")),
            {"onedata_output_dir": "local"},
        )
    except Exception as exc:  # správy môžu obsahovať dáta
        print(f"Fetch zlyhal ({type(exc).__name__}).", file=sys.stderr)
        return 1
    fetch_s = time.time() - started

    report = json.loads((run_dir / "somes_long_adapter_report.json").read_text(encoding="utf-8"))
    summary = {
        "run_id": run_id,
        "poll_s": round(poll_s, 1),
        "fetch_s": round(fetch_s, 1),
        "series_used": len(report.get("series_used", [])),
        "rows_in": report.get("rows_in"),
        "period_local": report.get("period_local"),
    }
    (run_dir.parent / "run_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
