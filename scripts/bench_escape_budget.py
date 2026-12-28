#!/usr/bin/env python3
"""Compiler escape/borrow-analysis wall-clock and peak-RSS budget gate.

Inspired by Odin's dev-2026-12 escape-analysis scaling checks: measures `xu check`
(type + ownership/borrow/escape analysis) wall time, reported `check=` phase time
(via `XU_TIMINGS=1`), and peak RSS against a large multi-module workspace (such
as `nexus/cmd/nexus_mcp` and `nexus/cmd/project`), with a deterministic
standalone synthetic fallback when no sibling workspace is checked out.
"""

from __future__ import annotations

import argparse
import os
import re
import resource
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

BENCH_ROOT = Path(__file__).resolve().parents[1]
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from product_compiler import ROOT as DEFAULT_XU_ROOT, product_compile_env, resolve_product_compiler

CHECK_TIMING_RE = re.compile(r"(?m)^timings:.*\bcheck=(\d+)ms\b")
TOTAL_TIMING_RE = re.compile(r"(?m)^timings:.*\btotal=(\d+)ms\b")


@dataclass(frozen=True)
class CheckMeasurement:
    target: str
    wall_s: float
    check_ms: int | None
    total_ms: int | None
    peak_rss_mib: float
    files_checked: int | None
    decls_checked: int | None


def _maxrss_to_mib(raw_maxrss: int) -> float:
    # Darwin wait4 ru_maxrss is bytes; Linux wait4 ru_maxrss is KiB.
    if sys.platform == "darwin":
        return raw_maxrss / (1024.0 * 1024.0)
    return raw_maxrss / 1024.0


def parse_timings_output(text: str) -> tuple[int | None, int | None, int | None, int | None]:
    check_m = CHECK_TIMING_RE.search(text)
    total_m = TOTAL_TIMING_RE.search(text)
    files_m = re.search(r"Checked\s+(\d+)\s+file\(s\):\s+(\d+)\s+declaration\(s\)\s+OK", text)
    return (
        int(check_m.group(1)) if check_m else None,
        int(total_m.group(1)) if total_m else None,
        int(files_m.group(1)) if files_m else None,
        int(files_m.group(2)) if files_m else None,
    )


def generate_synthetic_workspace(root: Path, n_modules: int = 24) -> Path:
    """Generate a multi-module borrow/escape stress workspace for CI without sibling repos."""
    root.mkdir(parents=True, exist_ok=True)
    (root / "xu.xun").write_text("module: synth/escape_budget\nversion: !ver 0.1.0\n", encoding="utf-8")
    for idx in range(n_modules):
        mod_dir = root / f"m{idx:02d}"
        mod_dir.mkdir(parents=True, exist_ok=True)
        lines = [
            f"@synth/escape_budget/m{idx:02d}",
            "",
            "pub struct Node {",
            "    pub id int",
            "    pub data []int",
            "    pub label string",
            "}",
            "",
            "pub fn (n $&Node) push_scaled(x int) {",
            "    n.data.push(x + n.id)",
            "}",
            "",
            "pub fn make_node(seed int) Node {",
            "    $vals := []int{}",
            "    for i in 0:8 {",
            "        vals.push((seed * 17 + i) & 255)",
            "    }",
            '    << Node{id: seed, data: ~vals, label: "node-" + str(seed)}',
            "}",
            "",
            "pub fn borrow_fold(n &Node) int {",
            "    $acc := n.id + n.label.len",
            "    for i in 0:n.data.len {",
            "        acc += n.data[i]",
            "    }",
            "    << acc",
            "}",
            "",
            "pub fn run_mod(seed int) int {",
            "    $acc := 0",
            "    for i in 0:4 {",
            "        $node := make_node(seed + i)",
            "        node.push_scaled(borrow_fold(&node))",
            "        acc += borrow_fold(&node)",
            "    }",
            "    << acc",
            "}",
            "",
        ]
        (mod_dir / "mod.xu").write_text("\n".join(lines), encoding="utf-8")

    main_lines = ["@main"]
    for idx in range(n_modules):
        main_lines.append(f"#synth/escape_budget/m{idx:02d}")
    main_lines.extend(["", "fn main() int {", "    $total := 0"])
    for idx in range(n_modules):
        main_lines.append(f"    total += m{idx:02d}.run_mod({idx + 1})")
    main_lines.extend(["    if total == 0 { << 1 }", "    << 0", "}"])
    (root / "main.xu").write_text("\n".join(main_lines) + "\n", encoding="utf-8")
    return root / "main.xu"


def run_check_measured(xu_bin: Path, target: Path, xu_root: Path, timeout_s: int = 120) -> CheckMeasurement:
    with tempfile.TemporaryDirectory(prefix="xu-escape-budget-") as td:
        tdir = Path(td)
        env = product_compile_env(tdir / "cache", tdir / "home", root=xu_root)
        env["XU_TIMINGS"] = "1"
        cmd = [str(xu_bin), "check", str(target)]
        ru_before = resource.getrusage(resource.RUSAGE_CHILDREN)
        t0 = time.monotonic()
        proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        _, status, ru_after = os.wait4(proc.pid, 0)
        wall_s = time.monotonic() - t0
        out = proc.stdout.read() if proc.stdout else ""
        err = proc.stderr.read() if proc.stderr else ""
        if proc.stdout:
            proc.stdout.close()
        if proc.stderr:
            proc.stderr.close()
        rc = os.waitstatus_to_exitcode(status)
        if rc != 0:
            raise RuntimeError(f"`xu check {target}` failed (rc={rc}):\n{err}\n{out}")
        # ru_after from wait4 reflects this child process's peak RSS on macOS/Linux.
        _ = ru_before
        peak_rss_mib = _maxrss_to_mib(ru_after.ru_maxrss)
        check_ms, total_ms, files_n, decls_n = parse_timings_output(out + "\n" + err)
        return CheckMeasurement(
            target=str(target),
            wall_s=wall_s,
            check_ms=check_ms,
            total_ms=total_ms,
            peak_rss_mib=peak_rss_mib,
            files_checked=files_n,
            decls_checked=decls_n,
        )


def check_budget(
    m: CheckMeasurement,
    *,
    max_check_ms: int | None,
    max_wall_s: float,
    max_rss_mib: float,
) -> list[str]:
    violations: list[str] = []
    if max_check_ms is not None and m.check_ms is not None and m.check_ms > max_check_ms:
        violations.append(f"check_ms={m.check_ms} > budget {max_check_ms}ms")
    if m.wall_s > max_wall_s:
        violations.append(f"wall_s={m.wall_s:.3f} > budget {max_wall_s:.3f}s")
    if m.peak_rss_mib > max_rss_mib:
        violations.append(f"peak_rss_mib={m.peak_rss_mib:.1f} > budget {max_rss_mib:.1f} MiB")
    return violations


def default_targets(workspace_root: Path, synthetic: bool, tmp_dir: Path) -> tuple[list[Path], str]:
    if not synthetic:
        nexus_root = workspace_root / "nexus"
        candidates = [nexus_root / "cmd" / "nexus_mcp", nexus_root / "cmd" / "project"]
        existing = [c for c in candidates if c.is_dir()]
        if existing:
            return existing, "nexus"
    return [generate_synthetic_workspace(tmp_dir / "synth_ws")], "synthetic"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Measure and gate Xu escape/borrow-analysis latency and peak RSS.")
    parser.add_argument("--xu", type=Path, default=None, help="Path to xu compiler binary.")
    parser.add_argument("--xu-root", type=Path, default=DEFAULT_XU_ROOT, help="Path to xu repository root.")
    parser.add_argument("--target", type=Path, action="append", default=None, help="Explicit file/package target(s) to check.")
    parser.add_argument("--synthetic", action="store_true", help="Force standalone synthetic multi-module workspace.")
    parser.add_argument("--max-check-ms", type=int, default=None, help="Override max reported check= phase time in ms.")
    parser.add_argument("--max-wall-s", type=float, default=None, help="Override max wall-clock time in seconds.")
    parser.add_argument("--max-rss-mib", type=float, default=None, help="Override max peak RSS in MiB.")
    args = parser.parse_args(argv)

    xu_bin = args.xu.expanduser().resolve() if args.xu else resolve_product_compiler()
    xu_root = args.xu_root.expanduser().resolve()

    with tempfile.TemporaryDirectory(prefix="xu-escape-ws-") as td:
        if args.target:
            targets = [t.expanduser().resolve() for t in args.target]
            mode = "explicit"
        else:
            targets, mode = default_targets(BENCH_ROOT.parent, args.synthetic, Path(td))

        max_check_ms = args.max_check_ms if args.max_check_ms is not None else (2500 if mode != "synthetic" else 1500)
        max_wall_s = args.max_wall_s if args.max_wall_s is not None else (10.0 if mode != "synthetic" else 5.0)
        max_rss_mib = args.max_rss_mib if args.max_rss_mib is not None else (768.0 if mode != "synthetic" else 384.0)

        failed = False
        for tgt in targets:
            m = run_check_measured(xu_bin, tgt, xu_root)
            violations = check_budget(
                m,
                max_check_ms=max_check_ms,
                max_wall_s=max_wall_s,
                max_rss_mib=max_rss_mib,
            )
            ck_str = f"{m.check_ms}ms" if m.check_ms is not None else "n/a"
            status = "FAIL" if violations else "PASS"
            print(
                f"escape-budget[{mode}] {status}: target={m.target} "
                f"files={m.files_checked} decls={m.decls_checked} "
                f"check_ms={ck_str} wall_s={m.wall_s:.3f} peak_rss_mib={m.peak_rss_mib:.1f}"
            )
            if violations:
                failed = True
                for v in violations:
                    print(f"  violation: {v}", file=sys.stderr)
        return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
