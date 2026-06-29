#!/usr/bin/env python3
"""Acceptance gate for the fixed-connectivity design fix (sr_design_fix_handoff.md §4).

Run a short multi-run sim with the patched simulator, then point this at its output
directory. It checks the gates that decide whether the fix took:

  1. CONNECTIVITY IDENTICAL AND COMPLETE ACROSS RUNS -- the ORN->PN and ORN->LN
     wiring must be fingerprinted on every run, have the expected edge counts,
     and have the same fingerprint on every run. This catches both random rewiring
     and API failures where duplicate/explicit sparse edges are silently lost.
  2. EVERY RUN FIRES -- each run records > 0 PN spikes (no "run 1 silent" regression).
  3. RUNS DIFFER -- PN spike trains are not all identical, confirming the ORN
     membrane noise still provides the per-run variability the SR experiment needs.

Pure numpy/pandas/tables, so it runs inside the image (no GeNN). Exits non-zero if
any gate fails.

Usage (inside the image, from cluster_sr):
    "$RT" exec beegenn_sleep.sif python3 check_fixed_connectivity.py outputs/<sim_name>
    "$RT" exec beegenn_sleep.sif python3 check_fixed_connectivity.py --outputs outputs   # all sims
"""

import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from constants import EXPECTED_EDGES
from dataset import read_pn_spikes, run_files, run_id

# If the network is deliberately rescaled, pass --no-edge-counts and document it.
REQUIRED_SYNAPSES = tuple(EXPECTED_EDGES)


def check_sim(sim_dir, check_edge_counts=True):
    """Check the gates for one sim directory. Returns (passed: bool, report: str)."""
    sim_dir = Path(sim_dir)
    name = sim_dir.name
    lines = [f"=== {name} ==="]
    ok = True

    h5_files = run_files(sim_dir)
    ran = {run_id(rf) for rf in h5_files}

    # ---- Gate 1: connectivity identical, complete, and right-sized across runs ----
    fp_path = sim_dir / "connectivity_fingerprint.csv"
    if not fp_path.exists():
        lines.append("  [1] connectivity   FAIL  (no connectivity_fingerprint.csv — "
                     "is this the patched simulator?)")
        ok = False
        runs_with_conn = set()
    else:
        fp = pd.read_csv(fp_path)
        required_cols = {"run", "synapse", "n_edges", "sha1"}
        missing_cols = required_cols - set(fp.columns)
        if missing_cols:
            lines.append(f"  [1] connectivity   FAIL  (fingerprint CSV missing columns "
                         f"{sorted(missing_cols)})")
            ok = False
            runs_with_conn = set()
        else:
            fp["run"] = fp["run"].astype(int)
            runs_with_conn = set(fp["run"].unique())
            g1 = True
            detail = []

            # If h5 files exist, every run must have fingerprints. If h5 files are absent,
            # still validate the fingerprints that exist; gate 2 will fail the absent runs.
            expected_runs = ran if ran else runs_with_conn
            for syn in REQUIRED_SYNAPSES:
                grp = fp[fp["synapse"] == syn]
                if grp.empty:
                    detail.append(f"{syn}: MISSING")
                    g1 = False
                    continue
                by_run = grp.groupby("run")
                rows_per_run = by_run.size()
                missing_runs = sorted(expected_runs - set(rows_per_run.index))
                duplicate_runs = sorted(rows_per_run[rows_per_run != 1].index.tolist())
                n_unique_sha = grp["sha1"].nunique()
                n_unique_edges = grp["n_edges"].nunique()
                edge_values = sorted(map(int, grp["n_edges"].unique()))

                parts = [f"{syn}: {len(grp)} rows", f"edges={edge_values}",
                         f"sha1={n_unique_sha} distinct"]
                if missing_runs:
                    parts.append(f"missing runs {missing_runs}")
                    g1 = False
                if duplicate_runs:
                    parts.append(f"duplicate fingerprint rows for runs {duplicate_runs}")
                    g1 = False
                if n_unique_sha != 1:
                    g1 = False
                if n_unique_edges != 1:
                    g1 = False
                if check_edge_counts:
                    expected_edges = EXPECTED_EDGES[syn]
                    if edge_values != [expected_edges]:
                        parts.append(f"EXPECTED {expected_edges}")
                        g1 = False
                detail.append(", ".join(parts))

            extra_syn = sorted(set(fp["synapse"]) - set(REQUIRED_SYNAPSES))
            if extra_syn:
                detail.append(f"extra synapses ignored: {extra_syn}")

            lines.append(f"  [1] connectivity   {'PASS' if g1 else 'FAIL'}  "
                         f"({'; '.join(detail)})")
            ok = ok and g1

    # ---- Gates 2 & 3: firing + variability ---------------------------------------
    if not h5_files:
        lines.append("  [2] firing         FAIL  (no run h5 files found)")
        lines.append("  [3] runs differ    FAIL  (no run h5 files found)")
        return False, "\n".join(lines)

    counts, fingerprints = [], []
    for rf in h5_files:
        sp = read_pn_spikes(rf)
        counts.append(len(sp))
        # Round spike times to the recording grid before hashing so float jitter cannot
        # make identical trains look different. Use a deterministic byte hash; Python's
        # built-in hash is intentionally salted per process.
        key = np.round(sp.astype(np.float64), 3).tobytes() if len(sp) else b""
        fingerprints.append(hashlib.sha1(key).hexdigest())

    # Gate 2: every run fires
    silent = [run_id(rf) for rf, c in zip(h5_files, counts) if c == 0]
    g2 = len(silent) == 0
    lines.append(f"  [2] firing         {'PASS' if g2 else 'FAIL'}  "
                 f"(PN spikes/run = {counts}{'' if g2 else f'; SILENT runs {silent}'})")
    ok = ok and g2

    # Gate 3: runs differ (not all spike trains identical)
    g3 = len(set(fingerprints)) > 1
    lines.append(f"  [3] runs differ    {'PASS' if g3 else 'FAIL'}  "
                 f"({len(set(fingerprints))} distinct PN spike trains over {len(h5_files)} runs)")
    ok = ok and g3

    # Cross-check: connectivity was fingerprinted for every run that ran
    if runs_with_conn and ran - runs_with_conn:
        lines.append(f"  [!] runs missing a connectivity fingerprint: {sorted(ran - runs_with_conn)}")
        ok = False

    return ok, "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sim_dir", nargs="?", help="a single sim output dir, e.g. outputs/sr_p0_r0_c0_n0_ab")
    ap.add_argument("--outputs", help="check every sr_* sim under this outputs dir")
    ap.add_argument("--no-edge-counts", action="store_true",
                    help="skip the hard-coded 9600/48000 edge-count checks (only for deliberately rescaled networks)")
    args = ap.parse_args()

    if args.outputs:
        sim_dirs = sorted(p for p in Path(args.outputs).glob("sr_*") if p.is_dir())
    elif args.sim_dir:
        sim_dirs = [Path(args.sim_dir)]
    else:
        ap.error("give a sim_dir or --outputs")

    if not sim_dirs:
        print("no sim directories found", file=sys.stderr)
        sys.exit(2)

    all_ok = True
    for d in sim_dirs:
        ok, report = check_sim(d, check_edge_counts=not args.no_edge_counts)
        print(report)
        all_ok = all_ok and ok

    print("\n" + ("ACCEPTANCE: PASS — fix took; fixed ORN wiring is complete/identical, "
                  "runs fire, and membrane-noise variability remains."
                  if all_ok else
                  "ACCEPTANCE: FAIL — see the failing gate(s) above; do NOT trust the re-test yet."))
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
