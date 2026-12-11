"""Domino import consistency (OI-08 / spec W27: node 209 ExplainablePredictionPiece removed)."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
IMPORT = ROOT / "domino_import" / "UC3.3_SOMES.json"
REMOVED_PIECES = {"ExplainablePredictionPiece"}


def _load() -> dict:
    return json.loads(IMPORT.read_text(encoding="utf-8"))


def test_import_has_28_nodes_without_node_209():
    d = _load()
    ids = set(d["workflowPieces"])
    assert len(ids) == 28
    assert ids == set(d["workflowPiecesData"]) == {n["id"] for n in d["workflowNodes"]}
    assert not any(i.startswith("209_") for i in ids)
    assert not {v["name"] for v in d["workflowPieces"].values()} & REMOVED_PIECES


def test_edges_reference_existing_nodes():
    d = _load()
    ids = set(d["workflowPieces"])
    for e in d["workflowEdges"]:
        assert e["source"] in ids and e["target"] in ids, e["id"]


def test_node_212_still_runs_after_208():
    d = _load()
    pairs = {(e["source"].split("_")[0], e["target"].split("_")[0]) for e in d["workflowEdges"]}
    assert ("208", "212") in pairs


def test_every_import_piece_exists_and_uses_one_image():
    d = _load()
    images = {v["source_image"] for v in d["workflowPieces"].values()}
    assert len(images) == 1
    for v in d["workflowPieces"].values():
        assert (ROOT / "pieces" / v["name"] / "piece.py").is_file(), v["name"]
    for name in REMOVED_PIECES:
        assert not (ROOT / "pieces" / name).exists()


def test_metadata_maps_match_version():
    version = next(
        line.split("=", 1)[1].strip().strip('"')
        for line in (ROOT / "config.toml").read_text(encoding="utf-8").splitlines()
        if line.strip().startswith("VERSION")
    )
    image = f"ghcr.io/scditech/uc3_3_somes:{version}-group0"
    deps = json.loads((ROOT / ".domino" / "dependencies_map.json").read_text(encoding="utf-8"))
    assert deps["group0"]["source_image"] == image
    assert not set(deps["group0"]["pieces"]) & REMOVED_PIECES
    assert {v["source_image"] for v in _load()["workflowPieces"].values()} == {image}
    compiled = json.loads((ROOT / ".domino" / "compiled_metadata.json").read_text(encoding="utf-8"))
    assert not set(compiled) & REMOVED_PIECES
