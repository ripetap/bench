"""Unit and integration tests for scripts/bench_escape_budget.py."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import bench_escape_budget as beb
from product_compiler import resolve_product_compiler


def test_parse_timings_output():
    sample = "Checked 450 file(s): 15371 declaration(s) OK\ntimings: load=120ms check=345ms total=465ms\n"
    check_ms, total_ms, files_n, decls_n = beb.parse_timings_output(sample)
    assert check_ms == 345
    assert total_ms == 465
    assert files_n == 450
    assert decls_n == 15371


def test_check_budget_flags_regressions():
    m = beb.CheckMeasurement(
        target="nexus/cmd/nexus_mcp",
        wall_s=12.5,
        check_ms=3200,
        total_ms=3900,
        peak_rss_mib=900.0,
        files_checked=450,
        decls_checked=15371,
    )
    errs = beb.check_budget(m, max_check_ms=2500, max_wall_s=10.0, max_rss_mib=768.0)
    assert len(errs) == 3
    assert any("check_ms=3200" in e for e in errs)
    assert any("wall_s=12.500" in e for e in errs)
    assert any("peak_rss_mib=900.0" in e for e in errs)


def test_check_budget_passes_within_limits():
    m = beb.CheckMeasurement(
        target="synth",
        wall_s=0.45,
        check_ms=120,
        total_ms=250,
        peak_rss_mib=64.0,
        files_checked=25,
        decls_checked=120,
    )
    assert beb.check_budget(m, max_check_ms=1500, max_wall_s=5.0, max_rss_mib=384.0) == []


def test_generate_synthetic_workspace_layout(tmp_path: Path):
    entry = beb.generate_synthetic_workspace(tmp_path / "ws", n_modules=4)
    assert entry == tmp_path / "ws" / "main.xu"
    assert entry.is_file()
    assert (tmp_path / "ws" / "xu.xun").is_file()
    for idx in range(4):
        assert (tmp_path / "ws" / f"m{idx:02d}" / "mod.xu").is_file()


def test_synthetic_escape_budget_end_to_end():
    xu_root = beb.DEFAULT_XU_ROOT
    bin_xu = xu_root / "bin" / "xu"
    if not (bin_xu.is_file() and os.access(bin_xu, os.X_OK)):
        try:
            bin_xu = resolve_product_compiler()
        except SystemExit as exc:
            pytest.skip(f"hosted xu compiler unavailable: {exc}")
    rc = beb.main(["--xu", str(bin_xu), "--xu-root", str(xu_root), "--synthetic"])
    assert rc == 0
