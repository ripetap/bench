"""Tests for cross-run Xu/native ratio regression comparator."""
from __future__ import annotations

import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import compare_runs  # noqa: E402


def _write_run(root: Path, plat_rows: dict[str, list[dict]]) -> Path:
    for pid, benches in plat_rows.items():
        rdir = root / f"benchmark-reports-{pid}"
        rdir.mkdir(parents=True, exist_ok=True)
        payload = {"metadata": {"platform_id": pid}, "benches": benches}
        (rdir / f"benchmarks-{pid}.json").write_text(json.dumps(payload), encoding="utf-8")
    return root


def test_compare_runs_flags_multi_platform_regression_and_uses_shared_peers(tmp_path: Path):
    old_dir = _write_run(
        tmp_path / "old",
        {
            "linux-x64": [
                {"name": "loop_x", "category": "control", "xu_wall_ms": 10.0, "c_wall_ms": 10.0},
                {"name": "single_plat_jitter", "category": "algo", "xu_wall_ms": 10.0, "c_wall_ms": 10.0},
                {"name": "new_rust_only", "category": "algo", "xu_wall_ms": 10.0, "c_wall_ms": 10.0},
            ],
            "linux-arm64": [
                {"name": "loop_x", "category": "control", "xu_wall_ms": 10.0, "c_wall_ms": 10.0},
                {"name": "single_plat_jitter", "category": "algo", "xu_wall_ms": 10.0, "c_wall_ms": 10.0},
                {"name": "new_rust_only", "category": "algo", "xu_wall_ms": 10.0, "c_wall_ms": 10.0},
            ],
        },
    )
    new_dir = _write_run(
        tmp_path / "new",
        {
            "linux-x64": [
                {"name": "loop_x", "category": "control", "xu_wall_ms": 13.0, "c_wall_ms": 10.0},
                {"name": "single_plat_jitter", "category": "algo", "xu_wall_ms": 15.0, "c_wall_ms": 10.0},
                # rust was added in new_dir only; must still compare against shared C peer (10.0)
                {"name": "new_rust_only", "category": "algo", "xu_wall_ms": 10.0, "c_wall_ms": 10.0, "rust_wall_ms": 5.0},
            ],
            "linux-arm64": [
                {"name": "loop_x", "category": "control", "xu_wall_ms": 12.5, "c_wall_ms": 10.0},
                {"name": "single_plat_jitter", "category": "algo", "xu_wall_ms": 10.5, "c_wall_ms": 10.0},
                {"name": "new_rust_only", "category": "algo", "xu_wall_ms": 10.0, "c_wall_ms": 10.0, "rust_wall_ms": 5.0},
            ],
        },
    )

    shared, geomeans, regs, single_regs = compare_runs.compare_run_dirs(
        old_dir, new_dir, threshold=0.15, min_platforms=2
    )
    assert shared == ["linux-arm64", "linux-x64"]
    assert [g.platform for g in geomeans] == ["linux-arm64", "linux-x64"]
    for g in geomeans:
        assert "xu_wall" in g.deltas
        assert "c_wall" in g.deltas
        assert "xu/c" in g.deltas
    assert [r.bench for r in regs] == ["loop_x"]
    assert len(regs[0].platforms) == 2
    assert [r.bench for r in single_regs] == ["single_plat_jitter"]
    assert len(single_regs[0].platforms) == 1

    rc_fail = compare_runs.main(["--old", str(old_dir), "--new", str(new_dir), "--fail"])
    assert rc_fail == 1

    rc_single_still_fails = compare_runs.main(
        ["--old", str(old_dir), "--new", str(new_dir), "--exclude", "loop_x", "--fail"]
    )
    assert rc_single_still_fails == 1

    rc_excluded_both = compare_runs.main(
        [
            "--old",
            str(old_dir),
            "--new",
            str(new_dir),
            "--exclude",
            "loop_x,single_plat_jitter",
            "--fail",
        ]
    )
    assert rc_excluded_both == 0

    rc_relaxed_single = compare_runs.main(
        [
            "--old",
            str(old_dir),
            "--new",
            str(new_dir),
            "--exclude",
            "loop_x",
            "--single-platform-threshold",
            "0.6",
            "--fail",
        ]
    )
    assert rc_relaxed_single == 0


def test_compare_runs_includes_cpp_wall_ms_in_native_keys(tmp_path: Path):
    assert "cpp_wall_ms" in compare_runs.NATIVE_KEYS
    old_dir = _write_run(
        tmp_path / "old_cpp",
        {
            "linux-x64": [{"name": "cpp_only", "category": "algo", "xu_wall_ms": 10.0, "cpp_wall_ms": 10.0}],
            "linux-arm64": [{"name": "cpp_only", "category": "algo", "xu_wall_ms": 10.0, "cpp_wall_ms": 10.0}],
        },
    )
    new_dir = _write_run(
        tmp_path / "new_cpp",
        {
            "linux-x64": [{"name": "cpp_only", "category": "algo", "xu_wall_ms": 12.5, "cpp_wall_ms": 10.0}],
            "linux-arm64": [{"name": "cpp_only", "category": "algo", "xu_wall_ms": 12.5, "cpp_wall_ms": 10.0}],
        },
    )
    _shared, _geomeans, regs, single_regs = compare_runs.compare_run_dirs(
        old_dir, new_dir, threshold=0.15, min_platforms=2
    )
    assert [r.bench for r in regs] == ["cpp_only"]
    assert single_regs == []


def test_compare_runs_loads_benchmarks_all_json_and_tracks_concurrency_go(tmp_path: Path):
    old_json = tmp_path / "old-all.json"
    new_json = tmp_path / "new-all.json"
    old_json.write_text(
        json.dumps(
            {
                "platforms": {
                    "macos-arm64": {
                        "benches": [
                            {
                                "name": "http_concurrent",
                                "cohort": "concurrency",
                                "category": "concurrency",
                                "xu_wall_ms": 100.0,
                                "go_wall_ms": 100.0,
                            }
                        ]
                    },
                    "linux-x64": {
                        "benches": [
                            {
                                "name": "http_concurrent",
                                "cohort": "concurrency",
                                "category": "concurrency",
                                "xu_wall_ms": 80.0,
                                "go_wall_ms": 100.0,
                            }
                        ]
                    },
                }
            }
        ),
        encoding="utf-8",
    )
    new_json.write_text(
        json.dumps(
            {
                "platforms": {
                    "macos-arm64": {
                        "benches": [
                            {
                                "name": "http_concurrent",
                                "cohort": "concurrency",
                                "category": "concurrency",
                                "xu_wall_ms": 125.0,
                                "go_wall_ms": 100.0,
                            }
                        ]
                    },
                    "linux-x64": {
                        "benches": [
                            {
                                "name": "http_concurrent",
                                "cohort": "concurrency",
                                "category": "concurrency",
                                "xu_wall_ms": 100.0,
                                "go_wall_ms": 100.0,
                            }
                        ]
                    },
                }
            }
        ),
        encoding="utf-8",
    )

    shared, geomeans, regs, single_regs = compare_runs.compare_run_dirs(
        old_json, new_json, threshold=0.15, min_platforms=2
    )
    assert shared == ["linux-x64", "macos-arm64"]
    assert single_regs == []
    assert len(regs) == 1
    assert regs[0].bench == "http_concurrent"
    assert regs[0].baseline == "go"
    assert len(regs[0].platforms) == 2
    by_plat = {g.platform: g.deltas for g in geomeans}
    assert round(by_plat["macos-arm64"]["conc xu/go"], 1) == 25.0
    assert round(by_plat["linux-x64"]["conc xu/go"], 1) == 25.0
    assert round(by_plat["macos-arm64"]["go_wall"], 1) == 0.0


def test_compare_runs_reports_host_drift_and_heterogeneous_shards(tmp_path: Path):
    old_json = tmp_path / "old-hosts.json"
    new_json = tmp_path / "new-hosts.json"
    h_m2 = {"cpu_model": "Apple M2 Pro (Virtual)", "logical_cpus": 5}
    h_m1 = {"cpu_model": "Apple M1 (Virtual)", "logical_cpus": 3}
    h_7763 = {"cpu_model": "AMD EPYC 7763", "logical_cpus": 4}
    h_9v74 = {"cpu_model": "AMD EPYC 9V74", "logical_cpus": 4}
    old_json.write_text(
        json.dumps(
            {
                "platforms": {
                    # Nested metadata.hosts schema (benchmarks-all.json)
                    "macos-arm64": {
                        "metadata": {"host": h_m2, "hosts": [h_m2]},
                        "benches": [{"name": "a", "xu_wall_ms": 10.0, "c_wall_ms": 10.0}],
                    },
                    # Flattened hosts schema (website/www/benchmarks.json)
                    "linux-x64": {
                        "host": h_7763,
                        "hosts": [h_7763],
                        "benches": [{"name": "a", "xu_wall_ms": 10.0, "c_wall_ms": 10.0}],
                    },
                }
            }
        ),
        encoding="utf-8",
    )
    new_json.write_text(
        json.dumps(
            {
                "platforms": {
                    "macos-arm64": {
                        "metadata": {"host": h_m1, "hosts": [h_m1]},
                        "benches": [{"name": "a", "xu_wall_ms": 11.0, "c_wall_ms": 11.0}],
                    },
                    "linux-x64": {
                        "host": h_7763,
                        "hosts": [h_7763, h_9v74],
                        "benches": [{"name": "a", "xu_wall_ms": 10.0, "c_wall_ms": 10.0}],
                    },
                }
            }
        ),
        encoding="utf-8",
    )
    notes = compare_runs.collect_host_drift(old_json, new_json)
    assert len(notes) == 2
    by_text = "\n".join(notes)
    assert "Apple M2 Pro (Virtual) (5c)" in by_text
    assert "Apple M1 (Virtual) (3c)" in by_text
    assert "heterogeneous shards in new run" in by_text
    assert "AMD EPYC 9V74 (4c)" in by_text

    report = compare_runs.format_markdown_report(
        ["linux-x64", "macos-arm64"],
        [],
        [],
        [],
        threshold=0.15,
        min_platforms=2,
        single_platform_threshold=0.25,
        host_drift=notes,
    )
    assert "#### Host / Shard Drift Notes" in report
    assert "AMD EPYC 9V74 (4c)" in report


def test_compare_runs_annotates_per_shard_host_attribution(tmp_path: Path):
    old_json = tmp_path / "old-shards.json"
    new_json = tmp_path / "new-shards.json"
    h_7763 = {"cpu_model": "AMD EPYC 7763", "logical_cpus": 4}
    h_9v74 = {"cpu_model": "AMD EPYC 9V74", "logical_cpus": 4}
    old_json.write_text(
        json.dumps(
            {
                "platforms": {
                    "linux-x64": {
                        "metadata": {
                            "hosts": [h_7763],
                            "shards": [
                                {"shard": 1, "shard_total": 3, "host": h_7763, "benches": ["bench_a"]},
                                {"shard": 2, "shard_total": 3, "host": h_7763, "benches": ["bench_b"]},
                            ],
                        },
                        "benches": [
                            {"name": "bench_a", "category": "algo", "xu_wall_ms": 10.0, "c_wall_ms": 10.0},
                            {"name": "bench_b", "category": "algo", "xu_wall_ms": 10.0, "c_wall_ms": 10.0},
                        ],
                    },
                    # Legacy platform without shards metadata remains compatible.
                    "linux-arm64": {
                        "benches": [
                            {"name": "bench_a", "category": "algo", "xu_wall_ms": 10.0, "c_wall_ms": 10.0},
                        ]
                    },
                }
            }
        ),
        encoding="utf-8",
    )
    new_json.write_text(
        json.dumps(
            {
                "platforms": {
                    "linux-x64": {
                        "metadata": {
                            "hosts": [h_7763, h_9v74],
                            "shards": [
                                {"shard": 1, "shard_total": 3, "host": h_9v74, "benches": ["bench_a"]},
                                {"shard": 2, "shard_total": 3, "host": h_7763, "benches": ["bench_b"]},
                            ],
                        },
                        "benches": [
                            {"name": "bench_a", "category": "algo", "xu_wall_ms": 14.0, "c_wall_ms": 10.0},
                            {"name": "bench_b", "category": "algo", "xu_wall_ms": 10.0, "c_wall_ms": 10.0},
                        ],
                    },
                    "linux-arm64": {
                        "benches": [
                            {"name": "bench_a", "category": "algo", "xu_wall_ms": 13.0, "c_wall_ms": 10.0},
                        ]
                    },
                }
            }
        ),
        encoding="utf-8",
    )
    shared, geomeans, regs, single_regs = compare_runs.compare_run_dirs(
        old_json, new_json, threshold=0.15, min_platforms=2
    )
    shard_notes = compare_runs.collect_bench_shard_notes(old_json, new_json, shared)
    assert shard_notes[("linux-x64", "bench_a")] == "S1/3 AMD EPYC 7763 (4c) -> S1/3 AMD EPYC 9V74 (4c)"
    assert shard_notes[("linux-x64", "bench_b")] == "S2/3 AMD EPYC 7763 (4c)"
    assert ("linux-arm64", "bench_a") not in shard_notes
    report = compare_runs.format_markdown_report(
        shared,
        geomeans,
        regs,
        single_regs,
        threshold=0.15,
        min_platforms=2,
        single_platform_threshold=0.25,
        bench_shard_notes=shard_notes,
    )
    assert "`linux-x64` [S1/3 AMD EPYC 7763 (4c) -> S1/3 AMD EPYC 9V74 (4c)]" in report
    assert "`linux-arm64`: 1.00x -> 1.30x" in report


def test_compare_runs_best_ms_confirmation_suppresses_vm_steal_spike(tmp_path: Path):
    old_json = tmp_path / "old-best.json"
    new_json = tmp_path / "new-best.json"
    old_json.write_text(
        json.dumps(
            {
                "platforms": {
                    "macos-x64": {
                        "benches": [
                            {
                                "name": "steal_spike",
                                "category": "string",
                                "xu_wall_ms": 10.0,
                                "c_wall_ms": 10.0,
                                "implementations": {
                                    "Xu": {"wall_ms": 10.0, "best_ms": 10.0, "text_bytes": 12000},
                                    "clang -O3": {"wall_ms": 10.0, "best_ms": 10.0, "text_bytes": 8000},
                                },
                            },
                            {
                                "name": "real_reg",
                                "category": "graphics",
                                "xu_wall_ms": 10.0,
                                "c_wall_ms": 10.0,
                                "implementations": {
                                    "Xu": {"wall_ms": 10.0, "best_ms": 10.0, "text_bytes": 12000},
                                    "clang -O3": {"wall_ms": 10.0, "best_ms": 10.0, "text_bytes": 8000},
                                },
                            },
                        ]
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    new_json.write_text(
        json.dumps(
            {
                "platforms": {
                    "macos-x64": {
                        "benches": [
                            {
                                "name": "steal_spike",
                                "category": "string",
                                "xu_wall_ms": 13.5,
                                "c_wall_ms": 10.0,
                                "implementations": {
                                    "Xu": {"wall_ms": 13.5, "best_ms": 9.5, "text_bytes": 12000},
                                    "clang -O3": {"wall_ms": 10.0, "best_ms": 10.0, "text_bytes": 8000},
                                },
                            },
                            {
                                "name": "real_reg",
                                "category": "graphics",
                                "xu_wall_ms": 13.5,
                                "c_wall_ms": 10.0,
                                "implementations": {
                                    "Xu": {"wall_ms": 13.5, "best_ms": 13.0, "text_bytes": 12132},
                                    "clang -O3": {"wall_ms": 10.0, "best_ms": 10.0, "text_bytes": 8000},
                                },
                            },
                        ]
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    _shared, _gm, regs, single_regs = compare_runs.compare_run_dirs(old_json, new_json)
    assert regs == []
    assert [r.bench for r in single_regs] == ["real_reg"]
    assert round(single_regs[0].max_factor, 2) == 1.30

    _shared2, _gm2, _regs2, raw_single = compare_runs.compare_run_dirs(
        old_json, new_json, confirm_with_best=False
    )
    assert sorted(r.bench for r in raw_single) == ["real_reg", "steal_spike"]

    text_deltas = compare_runs.collect_text_deltas(old_json, new_json)
    assert text_deltas == {("macos-x64", "steal_spike"): 0, ("macos-x64", "real_reg"): 132}
    report = compare_runs.format_markdown_report(
        ["macos-x64"], [], [], single_regs,
        threshold=0.15, min_platforms=2, single_platform_threshold=0.25,
        text_deltas=text_deltas,
    )
    assert "(Δ.text +132B)" in report


def test_compare_runs_splits_cross_cpu_single_platform_shifts_from_fail(tmp_path: Path):
    old_json = tmp_path / "old-cpu.json"
    new_json = tmp_path / "new-cpu.json"
    h_7763 = {"cpu_model": "AMD EPYC 7763", "logical_cpus": 4}
    h_9v74 = {"cpu_model": "AMD EPYC 9V74", "logical_cpus": 4}
    old_json.write_text(
        json.dumps(
            {
                "platforms": {
                    "linux-x64": {
                        "metadata": {
                            "hosts": [h_7763],
                            "shards": [
                                {"shard": 1, "shard_total": 2, "host": h_7763, "benches": ["cpu_shift"]},
                                {"shard": 2, "shard_total": 2, "host": h_7763, "benches": ["same_cpu"]},
                            ],
                        },
                        "benches": [
                            {"name": "cpu_shift", "category": "control", "xu_wall_ms": 10.0, "c_wall_ms": 10.0},
                            {"name": "same_cpu", "category": "algo", "xu_wall_ms": 10.0, "c_wall_ms": 10.0},
                        ],
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    new_json.write_text(
        json.dumps(
            {
                "platforms": {
                    "linux-x64": {
                        "metadata": {
                            "hosts": [h_7763, h_9v74],
                            "shards": [
                                {"shard": 1, "shard_total": 2, "host": h_9v74, "benches": ["cpu_shift"]},
                                {"shard": 2, "shard_total": 2, "host": h_7763, "benches": ["same_cpu"]},
                            ],
                        },
                        "benches": [
                            {"name": "cpu_shift", "category": "control", "xu_wall_ms": 14.0, "c_wall_ms": 10.0},
                            {"name": "same_cpu", "category": "algo", "xu_wall_ms": 14.0, "c_wall_ms": 10.0},
                        ],
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    cpu_changed = compare_runs.collect_bench_cpu_changed(old_json, new_json)
    assert cpu_changed == {("linux-x64", "cpu_shift")}
    out_md = tmp_path / "report.md"
    # Excluding same_cpu leaves only cross-CPU shift -> --fail exits 0 and emits informational section.
    rc_drift_only = compare_runs.main(
        ["--old", str(old_json), "--new", str(new_json), "--exclude", "same_cpu", "--out", str(out_md), "--fail"]
    )
    assert rc_drift_only == 0
    md_text = out_md.read_text(encoding="utf-8")
    assert "#### Host-Drift Single-Platform Shifts (Informational)" in md_text
    assert "`cpu_shift`" in md_text

    # Including same_cpu must still fail --fail.
    rc_same_cpu = compare_runs.main(["--old", str(old_json), "--new", str(new_json), "--fail"])
    assert rc_same_cpu == 1

