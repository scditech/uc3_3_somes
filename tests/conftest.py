"""Test setup: allow importing pieces without the Domino runtime installed.

Pieces import ``domino.base_piece.BasePiece`` (fallback ``local_compat``). Unit tests
only call pure helpers and static methods, so a minimal stand-in is enough when
neither package is available.
"""
from __future__ import annotations

import sys
import types

try:
    import domino.base_piece  # noqa: F401
except ModuleNotFoundError:
    try:
        import local_compat.base_piece  # noqa: F401
    except ModuleNotFoundError:
        class BasePiece:  # minimal stand-in
            results_path = None

            def __init__(self, *args, **kwargs):
                self.display_result = None

        pkg = types.ModuleType("local_compat")
        mod = types.ModuleType("local_compat.base_piece")
        mod.BasePiece = BasePiece
        pkg.base_piece = mod
        sys.modules["local_compat"] = pkg
        sys.modules["local_compat.base_piece"] = mod
