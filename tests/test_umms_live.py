"""D-091 – výlučne syntetické denné súbory a lokálny Fetch."""
import json

import pandas as pd
import pytest

from pieces.common_somes import umms_live as live
from pieces.common_somes.somes_long import load_frame_from_somes_long

DAY = "ModbusDataEH2026-01-01.txt"
NEXT = "ModbusDataEH2026-01-02.txt"


def row(stamp, number=1):
    return f"2026-01-{stamp}.000 " + " ".join([str(number)] * 28) + "\n"


class SyntheticFS(dict):
    def ls(self, path, detail):
        assert path == "synthetic" and detail
        return [{"name": name, "size": len(data), "type": "file"} for name, data in self.items()]

    def cat_file(self, path):
        return self[path].encode()


def test_growth_repeat_and_midnight(tmp_path, monkeypatch):
    fs = SyntheticFS({DAY: row("01 23:30:00"), "other.txt": "ignored"})
    assert live.poll_once(fs, "synthetic", tmp_path)["added_intervals"] == 1
    fs[DAY] += row("01 23:31:00", 3) * 2 + row("01 23:45:00")
    fs[NEXT] = row("02 00:00:00")
    report = live.poll_once(fs, "synthetic", tmp_path)
    assert report == {"changed": 2, "added_intervals": 2, "gaps": []}
    data = pd.read_parquet(tmp_path / "somes_long.parquet")
    assert len(data) == 84 and not data.duplicated(live.KEY).any()
    assert data.loc[data.datetime == data.datetime.min(), "value"].eq(2).all()
    assert live.load_state(tmp_path / "state.json") == {
        "last_file": NEXT, "watermark": "2026-01-01T23:00:00+00:00",
        "file_sizes": {name: len(fs[name]) for name in (DAY, NEXT)},
    }
    monkeypatch.setattr(fs, "cat_file", lambda path: pytest.fail("Opakované čítanie"))
    assert live.poll_once(fs, "synthetic", tmp_path)["changed"] == 0


def test_empty_gap_and_late_data(tmp_path):
    fs = SyntheticFS({DAY: ""})
    assert live.poll_once(fs, "synthetic", tmp_path)["added_intervals"] == 0
    assert live.load_state(tmp_path / "state.json")["watermark"] is None
    fs[DAY] = row("01 23:30:00")
    fs[NEXT] = row("02 00:00:00")
    live.poll_once(fs, "synthetic", tmp_path)
    report = json.loads((tmp_path / "report.json").read_text())
    assert report["gaps"] == [{"start": "2026-01-01T22:45:00+00:00",
                               "end_exclusive": "2026-01-01T23:00:00+00:00", "intervals": 1}]
    fs[DAY] += row("01 23:45:00")
    assert live.poll_once(fs, "synthetic", tmp_path) == {"changed": 1, "added_intervals": 1, "gaps": []}


def test_read_race_does_not_commit(tmp_path, monkeypatch):
    fs = SyntheticFS({DAY: row("01 12:00:00")})
    monkeypatch.setattr(fs, "cat_file", lambda path: b"")
    with pytest.raises(IOError):
        live.poll_once(fs, "synthetic", tmp_path)
    assert not (tmp_path / "state.json").exists()


def test_watch(tmp_path, monkeypatch):
    fs = SyntheticFS({DAY: row("01 12:00:00")})
    monkeypatch.setattr(live, "_source", lambda: (fs, "synthetic"))

    def sleep(seconds):
        assert seconds == 180
        if fs[DAY].count("\n") == 2:
            raise KeyboardInterrupt
        fs[DAY] += row("01 12:15:00")

    monkeypatch.setattr(live.time, "sleep", sleep)
    with pytest.raises(KeyboardInterrupt):
        live.main(["--watch", "--poll-seconds", "180", "--out", str(tmp_path)])
    assert live.load_state(tmp_path / "state.json")["watermark"] == "2026-01-01T11:15:00+00:00"


def test_once_reader_and_fetch(tmp_path, monkeypatch):
    from pieces.FetchEnergyDataPiece.models import InputModel
    from pieces.FetchEnergyDataPiece.piece import FetchEnergyDataPiece

    fs = SyntheticFS({DAY: row("01 12:00:00") + row("01 12:15:00")})
    monkeypatch.setattr(live, "_source", lambda: (fs, "synthetic"))
    dataset = tmp_path / "dataset"
    assert live.main(["--once", "--out", str(dataset)]) == 0
    frame, _ = load_frame_from_somes_long(pd.read_parquet(dataset / "somes_long.parquet"))
    assert len(frame) == 56
    prices = tmp_path / "prices.csv"
    pd.DataFrame({"datetime": frame.datetime.unique(), "price_eur_kwh": 0.1}).to_csv(prices, index=False)
    out = tmp_path / "results"
    out.mkdir()
    piece = FetchEnergyDataPiece.__new__(FetchEnergyDataPiece)
    piece.results_path = str(out)
    piece.piece_function(InputModel(load_csv=str(dataset), prices_csv=str(prices)),
                         {"onedata_output_dir": "local"})
    assert len(pd.read_parquet(out / "merged_energy_data.parquet")) == 56


def test_initial_batch_and_sanitized_failure(tmp_path, monkeypatch, capsys):
    fs = SyntheticFS({NEXT: row("02 00:00:00"), DAY: row("01 23:45:00")})
    monkeypatch.setattr(live, "_source", lambda: (fs, "synthetic"))
    args = ["--once", "--out", str(tmp_path)]
    assert live.main(args) == 0
    before = (tmp_path / "state.json").read_bytes()
    assert len(pd.read_parquet(tmp_path / "somes_long.parquet")) == 56
    fs[NEXT] += row("02 00:15:00")

    def fail(path):
        raise IOError("synthetic-private-marker")

    monkeypatch.setattr(fs, "cat_file", fail)
    assert live.main(args) == 1
    assert (tmp_path / "state.json").read_bytes() == before
    stdout, stderr = capsys.readouterr()
    assert "synthetic-private-marker" not in stdout + stderr


def test_autumn_keeps_both_hours(tmp_path):
    name = "ModbusDataEH2026-10-25.txt"
    samples = "".join(row(f"25 02:{minute}:00", value).replace("01-25", "10-25").replace(".000", ".123")
                      for value in (1, 2) for minute in ("00", "15", "30", "45"))
    report = live.poll_once(SyntheticFS({name: samples}), "synthetic", tmp_path)
    assert report == {"changed": 1, "added_intervals": 8, "gaps": []}
    data = pd.read_parquet(tmp_path / "somes_long.parquet")
    series = data[data.series_id == "Pine"]
    assert series.datetime.tolist() == list(pd.date_range("2026-10-25", periods=8, freq="15min", tz="UTC"))
    assert series.value.tolist() == [1] * 4 + [2] * 4


def test_spring_gap_and_nonexistent_time(tmp_path):
    name = "ModbusDataEH2026-03-29.txt"
    fs = SyntheticFS({name: (row("29 01:45:00") + row("29 03:00:00")).replace("01-29", "03-29")})
    assert live.poll_once(fs, "synthetic", tmp_path)["gaps"] == []
    fs[name] += row("29 02:15:00").replace("01-29", "03-29")
    report = live.poll_once(fs, "synthetic", tmp_path)
    assert report["issues"] == [{"file": name, "category": "dst", "error": "ValueError", "bad_rows": 1}]
    assert name not in live.load_state(tmp_path / "state.json")["file_sizes"]


@pytest.mark.parametrize("bad, category", [(row("01 25:00:00"), "timestamp"), ("\n", "columns"),
                                           ("2026-01-01 10:00:00 1\n", "columns")])
def test_one_percent_accepted(tmp_path, bad, category):
    fs = SyntheticFS({DAY: row("01 12:00:00") * 99 + bad})
    report = live.poll_once(fs, "synthetic", tmp_path)
    assert report["issues"] == [{"file": DAY, "category": category, "error": None, "bad_rows": 1}]
    assert report["added_intervals"] == 1
    assert live.poll_once(fs, "synthetic", tmp_path)["changed"] == 0


def test_rejected_day_retried_even_at_same_size(tmp_path):
    fs = SyntheticFS({DAY: row("01 99:00:00"), NEXT: row("02 00:00:00")})
    report = live.poll_once(fs, "synthetic", tmp_path)
    assert report == json.loads((tmp_path / "report.json").read_text())
    assert report["issues"] == [{"file": DAY, "category": "timestamp", "error": "ValueError", "bad_rows": 1}]
    assert report["added_intervals"] == 1
    assert live.load_state(tmp_path / "state.json")["file_sizes"] == {NEXT: len(fs[NEXT])}
    assert live.poll_once(fs, "synthetic", tmp_path)["changed"] == 1
    fs[DAY] = row("01 23:45:00")
    assert live.poll_once(fs, "synthetic", tmp_path) == {"changed": 1, "added_intervals": 1, "gaps": []}


def test_diagnose_safe_and_read_only(tmp_path, monkeypatch, capsys):
    fs = SyntheticFS({DAY: row("01 99:00:00", 876543) + "2026-01-01 secret 876543\n",
                      NEXT: row("02 00:00:00")})
    monkeypatch.setattr(live, "_source", lambda: (fs, "synthetic"))
    assert live.main(["--diagnose", "--out", str(tmp_path)]) == 0
    assert not list(tmp_path.iterdir())
    out, err = capsys.readouterr()
    assert "secret" not in out + err and "876543" not in out + err
    issue = json.loads(out)
    assert issue["file"] == DAY and issue["rows"] == issue["bad_rows"] == 2
    assert issue["columns"] == {"30": 1, "3": 1}
    assert {"line": 1, "timestamp": "2026-01-01 99:00:00.000", "category": "timestamp"} in issue["problems"]


def test_one_unreadable_file_does_not_block_next(tmp_path, monkeypatch):
    fs = SyntheticFS({DAY: row("01 12:00:00"), NEXT: row("02 00:00:00")})
    monkeypatch.setattr(fs, "cat_file", lambda path: b"" if path == DAY else fs[path].encode())
    report = live.poll_once(fs, "synthetic", tmp_path)
    assert report["added_intervals"] == 1
    assert report["issues"] == [{"file": DAY, "category": "other", "error": "OSError", "bad_rows": 0}]
    assert DAY not in live.load_state(tmp_path / "state.json")["file_sizes"]
