#!/usr/bin/env python3
"""Compare two benchmark runs (CI directories or benchmarks-all.json) for Xu regressions."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import re

NATIVE_KEYS = ("c_wall_ms", "cpp_wall_ms", "rust_wall_ms")
NATIVE_PEER_PREFIXES = ("clang ", "gcc ", "clang++ ", "g++ ", "rustc ")
REPORT_PATTERN = re.compile(r"^benchmark-reports-([a-z0-9_-]+)$")


@dataclass(frozen=True)
class PlatformComparison:
    platform: str
    baseline: str
    ratio_old: float
    ratio_new: float
    regression_factor: float


@dataclass(frozen=True)
class WorkloadRegression:
    bench: str
    category: str
    baseline: str
    platforms: list[PlatformComparison]

    @property
    def max_factor(self) -> float:
        return max(p.regression_factor for p in self.platforms)


@dataclass(frozen=True)
class PlatformGeomeanDelta:
    platform: str
    deltas: dict[str, float]


def _geomean(values: list[float]) -> float | None:
    pos = [v for v in values if v > 0 and math.isfinite(v)]
    if not pos:
        return None
    return math.exp(sum(math.log(v) for v in pos) / len(pos))


def load_run_platforms(run_path: Path) -> dict[str, dict]:
    """Load platform benchmark payloads from a JSON file or CI run directory."""
    if not run_path.exists():
        raise FileNotFoundError(f"Run path not found: {run_path}")
    if run_path.is_file():
        payload = json.loads(run_path.read_text(encoding="utf-8"))
        if isinstance(payload.get("platforms"), dict):
            platforms = {
                pid: pdata
                for pid, pdata in payload["platforms"].items()
                if isinstance(pdata, dict) and isinstance(pdata.get("benches"), list)
            }
            if platforms:
                return platforms
        if isinstance(payload.get("benches"), list):
            pid = str(payload.get("platform") or run_path.stem)
            return {pid: payload}
        raise ValueError(f"Unrecognized benchmark JSON schema in {run_path}")

    platforms = {}
    for entry in sorted(run_path.iterdir()):
        if not entry.is_dir():
            continue
        m = REPORT_PATTERN.match(entry.name)
        if not m:
            continue
        pid = m.group(1)
        json_path = entry / f"benchmarks-{pid}.json"
        if not json_path.is_file():
            continue
        platforms[pid] = json.loads(json_path.read_text(encoding="utf-8"))
    if not platforms:
        raise ValueError(f"No benchmark-reports-<plat>/benchmarks-<plat>.json found in {run_path}")
    return platforms


def _is_concurrency(old_b: dict, new_b: dict) -> bool:
    cohort = str(new_b.get("cohort") or old_b.get("cohort") or "").lower()
    cat = str(new_b.get("category") or old_b.get("category") or "").lower()
    return cohort == "concurrency" or cat == "concurrency"


def _compute_platform_geomeans(
    shared_plats: list[str],
    old_by_plat: dict[str, dict[str, dict]],
    new_by_plat: dict[str, dict[str, dict]],
    excluded: set[str],
) -> list[PlatformGeomeanDelta]:
    rows: list[PlatformGeomeanDelta] = []
    for pid in shared_plats:
        old_map = old_by_plat[pid]
        new_map = new_by_plat[pid]
        common = [k for k in new_map if k in old_map and k not in excluded]
        buckets: dict[str, tuple[list[float], list[float]]] = {
            "xu_wall": ([], []),
            "c_wall": ([], []),
            "rust_wall": ([], []),
            "go_wall": ([], []),
            "xu/c": ([], []),
            "xu/rust": ([], []),
            "conc xu/go": ([], []),
        }
        for name in common:
            ob, nb = old_map[name], new_map[name]
            xo, xn = float(ob.get("xu_wall_ms") or 0), float(nb.get("xu_wall_ms") or 0)
            if xo <= 0 or xn <= 0:
                continue
            buckets["xu_wall"][0].append(xo)
            buckets["xu_wall"][1].append(xn)
            for wall_lbl, key, ratio_lbl in (
                ("c_wall", "c_wall_ms", "xu/c"),
                ("rust_wall", "rust_wall_ms", "xu/rust"),
                ("go_wall", "go_wall_ms", "conc xu/go"),
            ):
                po, pn = float(ob.get(key) or 0), float(nb.get(key) or 0)
                if po > 0 and pn > 0:
                    buckets[wall_lbl][0].append(po)
                    buckets[wall_lbl][1].append(pn)
                    if ratio_lbl != "conc xu/go" or _is_concurrency(ob, nb):
                        buckets[ratio_lbl][0].append(xo / po)
                        buckets[ratio_lbl][1].append(xn / pn)
        deltas: dict[str, float] = {}
        for lbl, (ov, nv) in buckets.items():
            go, gn = _geomean(ov), _geomean(nv)
            if go and gn and go > 0:
                deltas[lbl] = (gn / go - 1.0) * 100.0
        rows.append(PlatformGeomeanDelta(platform=pid, deltas=deltas))
    return rows


def _extract_best_factor(old_b: dict, new_b: dict, baseline: str) -> float | None:
    old_impls = old_b.get("implementations")
    new_impls = new_b.get("implementations")
    if not isinstance(old_impls, dict) or not isinstance(new_impls, dict):
        return None
    xu_old_impl = old_impls.get("Xu") if isinstance(old_impls.get("Xu"), dict) else {}
    xu_new_impl = new_impls.get("Xu") if isinstance(new_impls.get("Xu"), dict) else {}
    xu_best_old = float(xu_old_impl.get("best_ms") or old_b.get("xu_best_ms") or 0)
    xu_best_new = float(xu_new_impl.get("best_ms") or new_b.get("xu_best_ms") or 0)
    if xu_best_old <= 0 or xu_best_new <= 0:
        return None
    if baseline == "go":
        cand_keys = ["go build"]
    else:
        cand_keys = [
            k for k in old_impls
            if k in new_impls and k.startswith(NATIVE_PEER_PREFIXES) and "-O0" not in k
        ]
    old_peers: list[float] = []
    new_peers: list[float] = []
    for k in cand_keys:
        oi = old_impls.get(k)
        ni = new_impls.get(k)
        if not isinstance(oi, dict) or not isinstance(ni, dict):
            continue
        ob = float(oi.get("best_ms") or 0)
        nb = float(ni.get("best_ms") or 0)
        if ob > 0 and nb > 0:
            old_peers.append(ob)
            new_peers.append(nb)
    if not old_peers or not new_peers:
        return None
    return (xu_best_new / min(new_peers)) / (xu_best_old / min(old_peers))


def _compare_pair(
    old_b: dict,
    new_b: dict,
    peer_keys: tuple[str, ...],
    *,
    baseline: str = "native",
    confirm_with_best: bool = True,
) -> tuple[float, float, float] | None:
    xu_old = float(old_b.get("xu_wall_ms") or 0)
    xu_new = float(new_b.get("xu_wall_ms") or 0)
    if xu_old <= 0 or xu_new <= 0:
        return None
    shared_peers = [
        k for k in peer_keys
        if float(old_b.get(k) or 0) > 0 and float(new_b.get(k) or 0) > 0
    ]
    if not shared_peers:
        return None
    best_old = min(float(old_b[k]) for k in shared_peers)
    best_new = min(float(new_b[k]) for k in shared_peers)
    ratio_old = xu_old / best_old
    ratio_new = xu_new / best_new
    wall_factor = ratio_new / ratio_old
    if confirm_with_best:
        best_factor = _extract_best_factor(old_b, new_b, baseline)
        if best_factor is not None:
            return ratio_old, ratio_new, min(wall_factor, best_factor)
    return ratio_old, ratio_new, wall_factor


def compare_run_dirs(
    old_dir: Path,
    new_dir: Path,
    *,
    threshold: float = 0.15,
    min_platforms: int = 2,
    single_platform_threshold: float = 0.25,
    exclude: set[str] | None = None,
    confirm_with_best: bool = True,
) -> tuple[list[str], list[PlatformGeomeanDelta], list[WorkloadRegression], list[WorkloadRegression]]:
    """Return shared platforms, platform geomean deltas, multi-platform and single-platform regressions."""
    old_plats = load_run_platforms(old_dir)
    new_plats = load_run_platforms(new_dir)
    shared_plats = sorted(set(old_plats) & set(new_plats))
    excluded = exclude or set()

    old_by_plat = {
        pid: {b["name"]: b for b in old_plats[pid].get("benches", []) if b.get("name")}
        for pid in shared_plats
    }
    new_by_plat = {
        pid: {b["name"]: b for b in new_plats[pid].get("benches", []) if b.get("name")}
        for pid in shared_plats
    }
    geomeans = _compute_platform_geomeans(shared_plats, old_by_plat, new_by_plat, excluded)

    all_benches: list[str] = []
    seen_benches: set[str] = set()
    categories: dict[str, str] = {}
    for pid in shared_plats:
        for name, item in new_by_plat[pid].items():
            if name not in seen_benches:
                seen_benches.add(name)
                all_benches.append(name)
            if name not in categories and item.get("category"):
                categories[name] = str(item["category"])

    multi_regs: list[WorkloadRegression] = []
    single_regs: list[WorkloadRegression] = []
    multi_cutoff = 1.0 + threshold
    single_cutoff = 1.0 + single_platform_threshold
    for bench in all_benches:
        if bench in excluded:
            continue
        for baseline, peer_keys in (("native", NATIVE_KEYS), ("go", ("go_wall_ms",))):
            flagged_multi: list[PlatformComparison] = []
            flagged_single: list[PlatformComparison] = []
            for pid in shared_plats:
                old_b = old_by_plat[pid].get(bench)
                new_b = new_by_plat[pid].get(bench)
                if not old_b or not new_b:
                    continue
                if baseline == "go" and not _is_concurrency(old_b, new_b):
                    continue
                res = _compare_pair(
                    old_b,
                    new_b,
                    peer_keys,
                    baseline=baseline,
                    confirm_with_best=confirm_with_best,
                )
                if res is None:
                    continue
                ratio_old, ratio_new, factor = res
                if factor > multi_cutoff:
                    flagged_multi.append(PlatformComparison(pid, baseline, ratio_old, ratio_new, factor))
                if factor > single_cutoff:
                    flagged_single.append(PlatformComparison(pid, baseline, ratio_old, ratio_new, factor))
            if len(flagged_multi) >= min_platforms:
                multi_regs.append(WorkloadRegression(bench, categories.get(bench, ""), baseline, flagged_multi))
            elif flagged_single:
                single_regs.append(WorkloadRegression(bench, categories.get(bench, ""), baseline, flagged_single))

    multi_regs.sort(key=lambda r: (-len(r.platforms), -r.max_factor, r.bench, r.baseline))
    single_regs.sort(key=lambda r: (-r.max_factor, -len(r.platforms), r.bench, r.baseline))
    return shared_plats, geomeans, multi_regs, single_regs


def _fmt_pct(val: float | None) -> str:
    if val is None:
        return "-"
    return f"{val:+.1f}%"


def _extract_hosts(pdata: dict) -> list[dict]:
    meta = pdata.get("metadata") if isinstance(pdata.get("metadata"), dict) else pdata
    hosts = meta.get("hosts")
    if isinstance(hosts, list) and hosts:
        return [h for h in hosts if isinstance(h, dict)]
    host = meta.get("host")
    if isinstance(host, dict):
        return [host]
    return []


def _fmt_host(host: dict) -> str:
    cpu = str(host.get("cpu_model") or "unknown")
    cpus = host.get("logical_cpus")
    if isinstance(cpus, int) and cpus > 0:
        return f"{cpu} ({cpus}c)"
    return cpu


def _fmt_host_list(hosts: list[dict]) -> str:
    seen: list[str] = []
    for h in hosts:
        label = _fmt_host(h)
        if label not in seen:
            seen.append(label)
    return " / ".join(seen) if seen else "unknown"


def collect_host_drift(old_dir: Path, new_dir: Path, shared_plats: list[str] | None = None) -> list[str]:
    """Return human-readable host drift or heterogeneous-shard notices per shared platform."""
    old_plats = load_run_platforms(old_dir)
    new_plats = load_run_platforms(new_dir)
    plats = shared_plats if shared_plats is not None else sorted(set(old_plats) & set(new_plats))
    notes: list[str] = []
    for pid in plats:
        old_hosts = _extract_hosts(old_plats.get(pid, {}))
        new_hosts = _extract_hosts(new_plats.get(pid, {}))
        old_sig = {
            (str(h.get("cpu_model") or "unknown"), int(h.get("logical_cpus") or 0))
            for h in old_hosts
        }
        new_sig = {
            (str(h.get("cpu_model") or "unknown"), int(h.get("logical_cpus") or 0))
            for h in new_hosts
        }
        parts: list[str] = []
        if old_sig and new_sig and old_sig != new_sig:
            parts.append(f"host changed: `{_fmt_host_list(old_hosts)}` -> `{_fmt_host_list(new_hosts)}`")
        if len(new_sig) > 1:
            parts.append(f"heterogeneous shards in new run: `{_fmt_host_list(new_hosts)}`")
        if len(old_sig) > 1:
            parts.append(f"heterogeneous shards in old run: `{_fmt_host_list(old_hosts)}`")
        if parts:
            notes.append(f"- `{pid}`: {'; '.join(parts)}")
    return notes


def _extract_bench_shards(pdata: dict) -> dict[str, tuple[int, int, dict | None]]:
    meta = pdata.get("metadata") if isinstance(pdata.get("metadata"), dict) else pdata
    shards = meta.get("shards")
    out: dict[str, tuple[int, int, dict | None]] = {}
    if not isinstance(shards, list):
        return out
    for entry in shards:
        if not isinstance(entry, dict):
            continue
        idx = entry.get("shard")
        total = entry.get("shard_total")
        benches = entry.get("benches")
        host = entry.get("host") if isinstance(entry.get("host"), dict) else None
        if not isinstance(idx, int) or not isinstance(total, int) or not isinstance(benches, list):
            continue
        for name in benches:
            if isinstance(name, str) and name:
                out[name] = (idx, total, host)
    return out


def collect_bench_shard_notes(
    old_dir: Path, new_dir: Path, shared_plats: list[str] | None = None
) -> dict[tuple[str, str], str]:
    """Return per-(platform, bench) shard/CPU attribution tags when drift or heterogeneity exists."""
    old_plats = load_run_platforms(old_dir)
    new_plats = load_run_platforms(new_dir)
    plats = shared_plats if shared_plats is not None else sorted(set(old_plats) & set(new_plats))
    notes: dict[tuple[str, str], str] = {}
    for pid in plats:
        old_hosts = _extract_hosts(old_plats.get(pid, {}))
        new_hosts = _extract_hosts(new_plats.get(pid, {}))
        old_sig = {
            (str(h.get("cpu_model") or "unknown"), int(h.get("logical_cpus") or 0))
            for h in old_hosts
        }
        new_sig = {
            (str(h.get("cpu_model") or "unknown"), int(h.get("logical_cpus") or 0))
            for h in new_hosts
        }
        has_drift = bool(old_sig and new_sig and old_sig != new_sig)
        has_hetero = len(old_sig) > 1 or len(new_sig) > 1
        if not (has_drift or has_hetero):
            continue
        old_shards = _extract_bench_shards(old_plats.get(pid, {}))
        new_shards = _extract_bench_shards(new_plats.get(pid, {}))
        for bench in set(old_shards) | set(new_shards):
            o_info = old_shards.get(bench)
            n_info = new_shards.get(bench)
            o_host = o_info[2] if o_info is not None else None
            n_host = n_info[2] if n_info is not None else None
            if o_info is not None and n_info is not None and o_host is not None and n_host is not None:
                o_s = (str(o_host.get("cpu_model") or "unknown"), int(o_host.get("logical_cpus") or 0))
                n_s = (str(n_host.get("cpu_model") or "unknown"), int(n_host.get("logical_cpus") or 0))
                if o_s != n_s:
                    notes[(pid, bench)] = f"S{o_info[0]}/{o_info[1]} {_fmt_host(o_host)} -> S{n_info[0]}/{n_info[1]} {_fmt_host(n_host)}"
                    continue
            if n_info is not None and n_host is not None:
                notes[(pid, bench)] = f"S{n_info[0]}/{n_info[1]} {_fmt_host(n_host)}"
    return notes


def collect_bench_cpu_changed(
    old_dir: Path, new_dir: Path, shared_plats: list[str] | None = None
) -> set[tuple[str, str]]:
    """Return ``(platform, bench)`` pairs whose shard CPU model or core count changed."""
    old_plats = load_run_platforms(old_dir)
    new_plats = load_run_platforms(new_dir)
    plats = shared_plats if shared_plats is not None else sorted(set(old_plats) & set(new_plats))
    changed: set[tuple[str, str]] = set()
    for pid in plats:
        old_shards = _extract_bench_shards(old_plats.get(pid, {}))
        new_shards = _extract_bench_shards(new_plats.get(pid, {}))
        for bench in set(old_shards) & set(new_shards):
            o_host = old_shards[bench][2]
            n_host = new_shards[bench][2]
            if o_host is None or n_host is None:
                continue
            o_s = (str(o_host.get("cpu_model") or "unknown"), int(o_host.get("logical_cpus") or 0))
            n_s = (str(n_host.get("cpu_model") or "unknown"), int(n_host.get("logical_cpus") or 0))
            if o_s != n_s:
                changed.add((pid, bench))
    return changed


def collect_text_deltas(
    old_dir: Path, new_dir: Path, shared_plats: list[str] | None = None
) -> dict[tuple[str, str], int]:
    """Return ``new_text_bytes - old_text_bytes`` for ``(platform, bench)`` when available."""
    old_plats = load_run_platforms(old_dir)
    new_plats = load_run_platforms(new_dir)
    plats = shared_plats if shared_plats is not None else sorted(set(old_plats) & set(new_plats))
    deltas: dict[tuple[str, str], int] = {}
    for pid in plats:
        old_map = {b["name"]: b for b in old_plats[pid].get("benches", []) if b.get("name")}
        new_map = {b["name"]: b for b in new_plats[pid].get("benches", []) if b.get("name")}
        for bench in set(old_map) & set(new_map):
            o_xu = (old_map[bench].get("implementations") or {}).get("Xu")
            n_xu = (new_map[bench].get("implementations") or {}).get("Xu")
            if not isinstance(o_xu, dict) or not isinstance(n_xu, dict):
                continue
            ot = int(o_xu.get("text_bytes") or 0)
            nt = int(n_xu.get("text_bytes") or 0)
            if ot > 0 and nt > 0:
                deltas[(pid, bench)] = nt - ot
    return deltas


def split_host_drift_single_regressions(
    single_regs: list[WorkloadRegression],
    cpu_changed: set[tuple[str, str]],
) -> tuple[list[WorkloadRegression], list[WorkloadRegression]]:
    """Split single-platform regressions into actionable vs cross-CPU host-drift shifts."""
    actionable: list[WorkloadRegression] = []
    drift_only: list[WorkloadRegression] = []
    for reg in single_regs:
        if reg.platforms and all((p.platform, reg.bench) in cpu_changed for p in reg.platforms):
            drift_only.append(reg)
        else:
            actionable.append(reg)
    return actionable, drift_only


def _format_platform_detail(
    p: PlatformComparison,
    bench: str,
    bench_shard_notes: dict[tuple[str, str], str] | None,
    text_deltas: dict[tuple[str, str], int] | None = None,
) -> str:
    note = bench_shard_notes.get((p.platform, bench)) if bench_shard_notes else None
    tag = f" [{note}]" if note else ""
    dt_tag = ""
    if text_deltas is not None and (p.platform, bench) in text_deltas:
        dt_tag = f" (Δ.text {text_deltas[(p.platform, bench)]:+d}B)"
    return f"`{p.platform}`{tag}: {p.ratio_old:.2f}x -> {p.ratio_new:.2f}x (**{p.regression_factor:.2f}x**){dt_tag}"


def format_markdown_report(
    shared_plats: list[str],
    geomeans: list[PlatformGeomeanDelta],
    regressions: list[WorkloadRegression],
    single_regressions: list[WorkloadRegression],
    *,
    threshold: float,
    min_platforms: int,
    single_platform_threshold: float,
    host_drift: list[str] | None = None,
    bench_shard_notes: dict[tuple[str, str], str] | None = None,
    host_drift_single_regressions: list[WorkloadRegression] | None = None,
    text_deltas: dict[tuple[str, str], int] | None = None,
    confirm_with_best: bool = True,
) -> str:
    metric_note = " (dual-metric: `min(wall_factor, best_factor)`)" if confirm_with_best else " (`wall_ms` only)"
    lines = [
        "### Cross-Run Xu Regression Audit",
        "",
        f"- **Shared platforms ({len(shared_plats)})**: {', '.join(f'`{p}`' for p in shared_plats)}",
        f"- **Multi-platform rule**: `(xu_new / peer_new) / (xu_old / peer_old) > {1.0 + threshold:.2f}`{metric_note} on at least `{min_platforms}` platform(s) (`peer` = best of C/C++/Rust for all workloads, plus Go for `concurrency` cohort)",
        f"- **Single-platform alert rule**: `> {1.0 + single_platform_threshold:.2f}` on 1+ platform(s)",
    ]
    if host_drift:
        lines.extend(["", "#### Host / Shard Drift Notes", "", *host_drift])
    lines.extend([
        "",
        "#### Platform Geomean Delta (new vs old)",
        "",
        "| Platform | `xu_wall` | `c_wall` | `rust_wall` | `go_wall` | `xu/c` | `xu/rust` | `conc xu/go` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for g in geomeans:
        d = g.deltas
        lines.append(
            f"| `{g.platform}` | {_fmt_pct(d.get('xu_wall'))} | {_fmt_pct(d.get('c_wall'))} | "
            f"{_fmt_pct(d.get('rust_wall'))} | {_fmt_pct(d.get('go_wall'))} | "
            f"{_fmt_pct(d.get('xu/c'))} | {_fmt_pct(d.get('xu/rust'))} | {_fmt_pct(d.get('conc xu/go'))} |"
        )

    lines.append("")
    lines.append("#### Multi-Platform Regressions")
    lines.append("")
    if not regressions:
        lines.append("No multi-platform regressions detected.")
    else:
        lines.append("| Workload | Category | Baseline | Flagged | Max factor | Platform details (old -> new, factor) |")
        lines.append("|---|---|---|---:|---:|---|")
        for reg in regressions:
            details = ", ".join(
                _format_platform_detail(p, reg.bench, bench_shard_notes, text_deltas)
                for p in reg.platforms
            )
            lines.append(
                f"| `{reg.bench}` | {reg.category or '-'} | `{reg.baseline}` | "
                f"{len(reg.platforms)}/{len(shared_plats)} | {reg.max_factor:.2f}x | {details} |"
            )

    lines.append("")
    lines.append("#### Single-Platform Severe Regression Alerts")
    lines.append("")
    if not single_regressions:
        lines.append("No single-platform severe regressions detected.")
    else:
        lines.append("| Workload | Category | Baseline | Flagged | Max factor | Platform details (old -> new, factor) |")
        lines.append("|---|---|---|---:|---:|---|")
        for reg in single_regressions:
            details = ", ".join(
                _format_platform_detail(p, reg.bench, bench_shard_notes, text_deltas)
                for p in reg.platforms
            )
            lines.append(
                f"| `{reg.bench}` | {reg.category or '-'} | `{reg.baseline}` | "
                f"{len(reg.platforms)}/{len(shared_plats)} | {reg.max_factor:.2f}x | {details} |"
            )

    if host_drift_single_regressions:
        lines.append("")
        lines.append("#### Host-Drift Single-Platform Shifts (Informational)")
        lines.append("")
        lines.append("| Workload | Category | Baseline | Flagged | Max factor | Platform details (old -> new, factor) |")
        lines.append("|---|---|---|---:|---:|---|")
        for reg in host_drift_single_regressions:
            details = ", ".join(
                _format_platform_detail(p, reg.bench, bench_shard_notes, text_deltas)
                for p in reg.platforms
            )
            lines.append(
                f"| `{reg.bench}` | {reg.category or '-'} | `{reg.baseline}` | "
                f"{len(reg.platforms)}/{len(shared_plats)} | {reg.max_factor:.2f}x | {details} |"
            )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--old", required=True, type=Path, help="Old CI run directory or benchmarks-all.json")
    ap.add_argument("--new", required=True, type=Path, help="New CI run directory or benchmarks-all.json")
    ap.add_argument("--threshold", type=float, default=0.15, help="Relative regression threshold (default: 0.15)")
    ap.add_argument("--min-platforms", type=int, default=2, help="Minimum flagged platforms (default: 2)")
    ap.add_argument(
        "--single-platform-threshold",
        type=float,
        default=0.25,
        help="Relative severe threshold for single-platform alerts (default: 0.25)",
    )
    ap.add_argument(
        "--no-best-confirm",
        dest="confirm_with_best",
        action="store_false",
        default=True,
        help="disable dual-metric best_ms confirmation and alert on raw wall_ms alone",
    )
    ap.add_argument("--exclude", default="", help="Comma-separated workload names to exclude")
    ap.add_argument("--out", type=Path, default=None, help="Optional file path to write the Markdown report")
    ap.add_argument("--fail", "--fail-on-regression", dest="fail", action="store_true", help="Exit 1 if any regression or severe alert is flagged")
    args = ap.parse_args(argv)

    exclude = {item.strip() for item in args.exclude.split(",") if item.strip()}
    shared_plats, geomeans, regressions, single_regressions = compare_run_dirs(
        args.old,
        args.new,
        threshold=args.threshold,
        min_platforms=args.min_platforms,
        single_platform_threshold=args.single_platform_threshold,
        exclude=exclude,
        confirm_with_best=args.confirm_with_best,
    )
    host_drift = collect_host_drift(args.old, args.new, shared_plats)
    bench_shard_notes = collect_bench_shard_notes(args.old, args.new, shared_plats)
    cpu_changed = collect_bench_cpu_changed(args.old, args.new, shared_plats)
    text_deltas = collect_text_deltas(args.old, args.new, shared_plats)
    actionable_single, drift_single = split_host_drift_single_regressions(single_regressions, cpu_changed)
    report = format_markdown_report(
        shared_plats,
        geomeans,
        regressions,
        actionable_single,
        threshold=args.threshold,
        min_platforms=args.min_platforms,
        single_platform_threshold=args.single_platform_threshold,
        host_drift=host_drift,
        bench_shard_notes=bench_shard_notes,
        host_drift_single_regressions=drift_single,
        text_deltas=text_deltas,
        confirm_with_best=args.confirm_with_best,
    )
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(report + "\n", encoding="utf-8")
    print(report)
    if args.fail and (regressions or actionable_single):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
