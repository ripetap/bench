#!/usr/bin/env python3
"""Calibrate scripts/shard_timings.json from a completed GitHub Actions bench run."""
from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS))

import bench_crosslang as suite  # noqa: E402

PLAT_MAP = {
    "Linux x86_64": "linux-x64",
    "Linux ARM64": "linux-arm64",
    "macOS ARM64 (Apple Silicon)": "macos-arm64",
    "macOS x86_64 (Intel)": "macos-x64",
    "Windows x86_64": "windows-x64",
    "Windows ARM64": "windows-arm64",
}

TS_LINE_RE = re.compile(r"^(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d+)Z\s+(.*)$")
COMP_ROW_RE = re.compile(r"^\d+\.\d+$")


def parse_job_log(log_text: str) -> dict[str, tuple[float, float]]:
    """Return {bench_name: (run_seconds, compile_seconds)} from one shard log."""
    start_ts: datetime | None = None
    in_comp = False
    prev_comp_ts: datetime | None = None
    by_run_end: dict[str, datetime] = {}
    run_order: list[str] = []
    comp_by_bench: dict[str, float] = {}

    for line in log_text.splitlines():
        m = TS_LINE_RE.match(line)
        if not m:
            continue
        ts = datetime.fromisoformat(m.group(1) + "+00:00")
        body = m.group(2)
        if "Running cross-language benchmark shard" in body:
            start_ts = ts
        elif body.startswith("# result: "):
            rec = json.loads(body[len("# result: ") :])
            bn = rec["bench"]
            if bn not in by_run_end:
                run_order.append(bn)
            by_run_end[bn] = ts
        elif body.startswith("## compile "):
            in_comp = True
            prev_comp_ts = ts
        elif body.startswith("## binary size "):
            in_comp = False
        elif in_comp:
            parts = body.split()
            if len(parts) >= 3 and COMP_ROW_RE.match(parts[-1]):
                bn = parts[-2]
                dt = (ts - prev_comp_ts).total_seconds() if prev_comp_ts else 0.0
                prev_comp_ts = ts
                comp_by_bench[bn] = comp_by_bench.get(bn, 0.0) + max(0.0, dt)

    cur = start_ts
    out: dict[str, tuple[float, float]] = {}
    for bn in run_order:
        rsec = (by_run_end[bn] - cur).total_seconds() if cur else 0.0
        cur = by_run_end[bn]
        out[bn] = (max(0.0, rsec), comp_by_bench.get(bn, 0.0))
    return out


def fetch_json(endpoint: str) -> dict:
    raw = subprocess.check_output(["gh", "api", endpoint], text=True)
    return json.loads(raw)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", type=int, required=True, help="Completed bench.yml Actions run ID")
    parser.add_argument("--repo", default="ripetap/bench", help="GitHub repository owner/name")
    parser.add_argument("--xu-version", required=True, help="Measured Xu release version, e.g. 0.21.7")
    parser.add_argument("--measured-date", required=True, help="ISO measurement date, e.g. 2026-12-30")
    parser.add_argument(
        "--out",
        type=Path,
        default=SCRIPTS / "shard_timings.json",
        help="Destination JSON path",
    )
    args = parser.parse_args()

    jobs_payload = fetch_json(f"repos/{args.repo}/actions/runs/{args.run_id}/jobs?per_page=100")
    jobs = jobs_payload.get("jobs", [])
    canonical = [b.name for b in suite.BENCHES]
    costs: dict[str, dict[str, int]] = {pid: {} for pid in suite.KNOWN_SHARD_PLATFORMS}

    for job in jobs:
        name = job.get("name", "")
        if job.get("conclusion") != "success":
            continue
        prefix = name.rsplit(" (", 1)[0] if " (" in name else name
        pid = PLAT_MAP.get(prefix)
        if pid is None or name.startswith("Build Xu"):
            continue
        log = subprocess.check_output(
            ["gh", "api", f"repos/{args.repo}/actions/jobs/{job['id']}/logs"],
            text=True,
            errors="replace",
        )
        for bn, (rsec, csec) in parse_job_log(log).items():
            costs[pid][bn] = max(1, int(round(rsec + csec)))

    ordered_platforms: dict[str, dict[str, int]] = {}
    for pid in suite.KNOWN_SHARD_PLATFORMS:
        missing = [bn for bn in canonical if bn not in costs[pid]]
        if missing:
            raise SystemExit(f"{pid}: missing benchmark timings in run {args.run_id}: {missing}")
        ordered_platforms[pid] = {bn: costs[pid][bn] for bn in canonical}

    payload = {
        "source_run_id": args.run_id,
        "xu_version": args.xu_version,
        "measured_date": args.measured_date,
        "unit": "seconds",
        "description": (
            f"Per-platform empirical CI wall-clock seconds (runtime + best-of-5 compile) "
            f"for all {len(canonical)} canonical benchmarks."
        ),
        "platforms": ordered_platforms,
    }
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.out} ({len(canonical)} benches × {len(ordered_platforms)} platforms)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
