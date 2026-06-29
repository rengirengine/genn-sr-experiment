#!/usr/bin/env python3
"""Check SR cluster run progress against sim_list.txt.

This is a lightweight cluster-side diagnostic for the common question "did my
1280-job matrix really stop at 640, and if so, where?". It does not need GeNN or
CUDA; it only inspects the expected simulation list, the ``outputs/`` tree, and
optionally the PBS stdout/stderr files in the current directory.
"""

from __future__ import annotations

import argparse
import glob
import re
from pathlib import Path


ERROR_RE = re.compile(
    r"error|fatal|traceback|killed|walltime|cuda|out of memory|oom|exceeded",
    re.IGNORECASE,
)
ARRAY_INDEX_RE = re.compile(r"\barray index\s+(\d+)\s+->\s+sim\s+(\S+)")


def read_sim_list(path: Path) -> list[str]:
    sims = [line.strip() for line in path.read_text().splitlines() if line.strip()]
    if not sims:
        raise SystemExit(f"empty sim list: {path}")
    return sims


def h5_count(outputs: Path, sim: str) -> int:
    return len(list((outputs / sim / "runs").glob("tracked_vars_*.h5")))


def classify_counts(sims: list[str], outputs: Path, expected_runs: int) -> list[tuple[int, str, int, str]]:
    rows = []
    for idx, sim in enumerate(sims):
        n = h5_count(outputs, sim)
        if n == expected_runs:
            status = "complete"
        elif n == 0:
            status = "missing"
        elif n < expected_runs:
            status = "short"
        else:
            status = "extra"
        rows.append((idx, sim, n, status))
    return rows


def complete_prefix(rows: list[tuple[int, str, int, str]]) -> int:
    n = 0
    for _, _, _, status in rows:
        if status != "complete":
            break
        n += 1
    return n


def show_examples(title: str, rows: list[tuple[int, str, int, str]], limit: int) -> None:
    if not rows:
        return
    print(f"\n{title} (showing up to {limit})")
    for idx, sim, n, status in rows[:limit]:
        print(f"  index={idx:4d}  {status:8s}  runs={n:2d}  sim={sim}")


def scan_logs(patterns: list[str], max_lines: int) -> None:
    paths: list[Path] = []
    for pat in patterns:
        paths.extend(Path(p) for p in glob.glob(pat))
    paths = sorted(set(paths))
    if not paths:
        print("\nNo PBS log files matched:", " ".join(patterns))
        return

    seen_indices: list[tuple[int, str, Path]] = []
    error_hits: list[tuple[Path, int, str]] = []
    for path in paths:
        try:
            text = path.read_text(errors="replace").splitlines()
        except OSError as exc:
            error_hits.append((path, 0, f"could not read log: {exc}"))
            continue
        for lineno, line in enumerate(text, 1):
            m = ARRAY_INDEX_RE.search(line)
            if m:
                seen_indices.append((int(m.group(1)), m.group(2), path))
            if ERROR_RE.search(line):
                error_hits.append((path, lineno, line.rstrip()))

    if seen_indices:
        indices = [i for i, _, _ in seen_indices]
        print(
            f"\nPBS stdout shows array indices min={min(indices)} max={max(indices)} "
            f"count_lines={len(seen_indices)}"
        )
    else:
        print("\nNo 'array index N -> sim ...' lines found in matched PBS logs.")

    if error_hits:
        print(f"\nSuspicious PBS stderr/stdout lines (showing up to {max_lines})")
        for path, lineno, line in error_hits[:max_lines]:
            loc = f"{path}:{lineno}" if lineno else str(path)
            print(f"  {loc}: {line}")
        if len(error_hits) > max_lines:
            print(f"  ... {len(error_hits) - max_lines} more")
    else:
        print("\nNo obvious error/fatal/traceback/killed/walltime/CUDA/OOM lines in matched logs.")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sim-list", default="../data_sr/sim_list.txt",
                    help="path to the generated sim_list.txt")
    ap.add_argument("--outputs", default="outputs",
                    help="cluster output directory containing <sim>/runs/tracked_vars_*.h5")
    ap.add_argument("--expected-runs", type=int, default=20,
                    help="expected tracked_vars_*.h5 files per simulation")
    ap.add_argument("--resubmit-list", default="resubmit_list.txt",
                    help="write every non-complete sim name here; use '' to disable")
    ap.add_argument("--log-glob", action="append", default=["sr_array.o*", "sr_array.e*"],
                    help="PBS log glob to scan; may be repeated")
    ap.add_argument("--show", type=int, default=20,
                    help="maximum incomplete/log examples to print")
    ap.add_argument("--split", type=int, default=None,
                    help="array split index used at submit time (RUNBOOK uses N/2). "
                         "Per-half completeness is reported around this index. Defaults to N/2.")
    args = ap.parse_args()

    sim_list = Path(args.sim_list)
    outputs = Path(args.outputs)
    sims = read_sim_list(sim_list)
    rows = classify_counts(sims, outputs, args.expected_runs)

    n_complete = sum(1 for *_, status in rows if status == "complete")
    n_missing = sum(1 for *_, status in rows if status == "missing")
    n_short = sum(1 for *_, status in rows if status == "short")
    n_extra = sum(1 for *_, status in rows if status == "extra")
    prefix = complete_prefix(rows)

    print(f"sim_list: {sim_list}  expected={len(sims)} simulations")
    print(f"outputs : {outputs}  expected_runs_per_sim={args.expected_runs}")
    print(f"summary : complete={n_complete} missing={n_missing} short={n_short} extra={n_extra}")
    print(f"complete contiguous prefix from sim_list start: {prefix}/{len(sims)}")

    # Per-array-half completeness. The RUNBOOK submits the matrix as two separate
    # qsub arrays (0..H-1 on one queue, H..N-1 on another), so the two halves can
    # succeed or fail independently. Comparing them directly is what tells a "second
    # half never ran" story apart from "the model crashed at index H".
    n = len(sims)
    split = args.split if args.split is not None else n // 2
    if 0 < split < n:
        lower = [r for r in rows if r[0] < split]
        upper = [r for r in rows if r[0] >= split]
        lo_done = sum(1 for *_, st in lower if st == "complete")
        up_done = sum(1 for *_, st in upper if st == "complete")
        print(
            f"per-half (split={split}): "
            f"lower[0:{split}] complete={lo_done}/{len(lower)}  "
            f"upper[{split}:{n}] complete={up_done}/{len(upper)}"
        )

    if prefix < len(sims):
        prev_sim = sims[prefix - 1] if prefix else "<none>"
        next_sim = sims[prefix]
        print(f"boundary: last complete index={prefix - 1} sim={prev_sim}")
        print(f"          first non-complete index={prefix} sim={next_sim}")

        # Classify the failure SHAPE instead of trusting a magic 640 constant.
        incomplete_idx = [r[0] for r in rows if r[3] != "complete"]
        contiguous_tail = incomplete_idx == list(range(prefix, n))
        if contiguous_tail and prefix > 0:
            tail_at_split = 0 < split < n and prefix == split
            where = "exactly the array split point" if tail_at_split else "a contiguous block"
            print(
                "\nDIAGNOSIS: every incomplete sim is one unbroken block at the END of the "
                f"list ({where}). PBS array sub-jobs are INDEPENDENT, so a single sim crashing "
                "at this index could not stop the ones after it. A clean tail like this instead "
                "means a whole qsub array (the upper half) never ran: still queued/held, "
                "rejected at submit, or killed at startup (bad queue, image/SIF missing, "
                "module load failure). Check the queue and that array's logs first; do NOT "
                "resubmit individual sims yet."
            )
        else:
            print(
                "\nDIAGNOSIS: incomplete sims are SCATTERED (not one tail block). That points "
                "at per-job failures — most often walltime overrun or GeNN/CUDA build errors — "
                "rather than a whole array half failing to launch. Inspect the per-sim logs and "
                "resubmit only the short/missing names below."
            )

    incomplete = [row for row in rows if row[3] != "complete"]
    show_examples("Incomplete simulations", incomplete, args.show)

    if args.resubmit_list:
        out = Path(args.resubmit_list)
        out.write_text("".join(f"{sim}\n" for _, sim, _, _ in incomplete))
        print(f"\nwrote {len(incomplete)} names to {out}")

    scan_logs(args.log_glob, args.show)


if __name__ == "__main__":
    main()
