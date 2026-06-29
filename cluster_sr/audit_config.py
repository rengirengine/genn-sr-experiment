#!/usr/bin/env python3
"""Preflight audit for generated SR BeeGenn config directories.

This is a cheap local/cluster guard that should be run BEFORE uploading/submitting a
large headline matrix. It catches the mistakes that would waste a headline run:

* stale generated dirs (wrong odor peak / old generator),
* sim_list and sim_index disagreement,
* missing _ab/_ba counterbalance,
* odor identity not preserved across order swap,
* malformed noise-source patching,
* simulation JSON/index mismatches.

It does not need GeNN. It only reads JSON/CSV files.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from constants import N_GLOM, PEAK_BINDING
from naming import condition_stem, order_of

EXPECTED_PEAK = PEAK_BINDING
RHO_TOL = 0.05          # loose enough for target rho=0 after non-negative clipping
PEAK_RTOL = 1e-6
PEAK_ATOL = 1e-9


def fail(errors, msg):
    errors.append("FAIL  " + msg)


def warn(warnings, msg):
    warnings.append("WARN  " + msg)


def load_json(path: Path):
    with path.open() as f:
        return json.load(f)


def audit(data_dir: Path, expected_peak=EXPECTED_PEAK, rho_tol=RHO_TOL,
          expected_runs: int | None = None, config: str = "auto"):
    errors, warnings = [], []
    data_dir = Path(data_dir)

    if not data_dir.is_dir():
        fail(errors, f"data dir does not exist: {data_dir}")
        return errors, warnings

    index_path = data_dir / "sim_index.csv"
    list_path = data_dir / "sim_list.txt"
    if not index_path.exists():
        fail(errors, f"missing {index_path}")
        return errors, warnings
    if not list_path.exists():
        fail(errors, f"missing {list_path}")
        return errors, warnings

    index = pd.read_csv(index_path)
    required_cols = {"sim", "pair", "rho_target", "rho_realized", "concentration", "orn_noise"}
    missing = required_cols - set(index.columns)
    if missing:
        fail(errors, f"sim_index missing columns {sorted(missing)}")
        return errors, warnings

    numeric_specs = {
        "rho_target": lambda x: np.isfinite(x) & (x >= 0.0) & (x <= 1.0),
        "rho_realized": lambda x: np.isfinite(x) & (x >= -1.0) & (x <= 1.0),
        "concentration": lambda x: np.isfinite(x) & (x > 0.0),
        "orn_noise": lambda x: np.isfinite(x) & (x >= 0.0),
    }
    for col, ok in numeric_specs.items():
        vals = index[col].astype(float).to_numpy()
        bad = ~ok(vals)
        if bad.any():
            examples = index.loc[bad, ["sim", col]].head(5).to_dict("records")
            fail(errors, f"invalid {col} values in sim_index: {examples}")

    sim_list = [s.strip() for s in list_path.read_text().splitlines() if s.strip()]
    if sim_list != index["sim"].astype(str).tolist():
        fail(errors, "sim_list.txt is not exactly the same order/content as sim_index.csv['sim']")
    if index["sim"].duplicated().any():
        dups = index.loc[index["sim"].duplicated(), "sim"].head(5).tolist()
        fail(errors, f"duplicate sim names in index, e.g. {dups}")

    # Every condition stem (everything except _ab/_ba) must have exactly one of each order.
    tmp = index.copy()
    tmp["stem"] = tmp["sim"].map(condition_stem)
    tmp["order"] = tmp["sim"].map(order_of)
    bad_stems = []
    for stem, grp in tmp.groupby("stem", sort=False):
        orders = sorted(grp["order"].tolist())
        if orders != ["ab", "ba"]:
            bad_stems.append((stem, orders))
    if bad_stems:
        fail(errors, f"{len(bad_stems)} condition stems are not exactly _ab + _ba; examples {bad_stems[:5]}")

    # The filenames include numeric indices, so duplicate numeric levels (e.g. noises
    # "1.4 1.4") would still produce unique files but break the analysis: pair-by-noise
    # tables use the numeric value as the key. Fail before such a matrix is submitted.
    duplicate_numeric = tmp.duplicated(
        ["pair", "rho_target", "concentration", "orn_noise", "order"], keep=False)
    if duplicate_numeric.any():
        examples = tmp.loc[duplicate_numeric,
                           ["sim", "pair", "rho_target", "concentration", "orn_noise", "order"]
                           ].head(8).to_dict("records")
        fail(errors, f"duplicate numeric condition levels (same pair/rho/conc/noise/order); "
                     f"analysis would overwrite them. Examples {examples}")

    # Rho constructor sanity.
    rho_err = (index["rho_realized"].astype(float) - index["rho_target"].astype(float)).abs()
    if len(rho_err) and float(rho_err.max()) > rho_tol:
        worst = index.loc[rho_err.idxmax(), ["sim", "rho_target", "rho_realized"]].to_dict()
        fail(errors, f"realized rho deviates by > {rho_tol}: worst {worst}")

    # Simulation JSON/index consistency and n_runs consistency.
    sim_runs = []
    for _, row in index.iterrows():
        sp = data_dir / "simulations" / f"{row['sim']}.json"
        if not sp.exists():
            fail(errors, f"missing simulation JSON {sp.relative_to(data_dir)}")
            continue
        sj = load_json(sp)
        sim_runs.append(int(sj.get("n_runs", -1)))
        if int(sj.get("n_runs", -1)) <= 0:
            fail(errors, f"{row['sim']} has non-positive n_runs={sj.get('n_runs')}")
        if not math.isclose(float(sj.get("orn_noise")), float(row["orn_noise"]), rel_tol=0, abs_tol=1e-12):
            fail(errors, f"orn_noise mismatch for {row['sim']}: json={sj.get('orn_noise')} index={row['orn_noise']}")
        exp = sj.get("experiment_name")
        if not exp or not (data_dir / "protocols" / f"{exp}.json").exists():
            fail(errors, f"{row['sim']} points to missing protocol {exp!r}")
    if sim_runs:
        vals = sorted(set(sim_runs))
        if len(vals) != 1:
            fail(errors, f"inconsistent n_runs across simulations: {vals}")
        if expected_runs is not None and vals != [expected_runs]:
            fail(errors, f"n_runs is {vals}, expected {expected_runs}")

    # Protocol checks by _ab/_ba pair: order swap only, odor identity and vectors preserved.
    for stem, grp in tmp.groupby("stem", sort=False):
        if set(grp["order"]) != {"ab", "ba"}:
            continue
        rows = {r["order"]: r for _, r in grp.iterrows()}
        prot = {}
        for order, r in rows.items():
            sj = load_json(data_dir / "simulations" / f"{r['sim']}.json")
            pp = data_dir / "protocols" / f"{sj['experiment_name']}.json"
            prot[order] = load_json(pp)
        keys_ab = list(prot["ab"].get("odors", {}).keys())
        keys_ba = list(prot["ba"].get("odors", {}).keys())
        if keys_ab != ["odorA", "odorB"] or keys_ba != ["odorB", "odorA"]:
            fail(errors, f"bad odor insertion order for {stem}: ab={keys_ab}, ba={keys_ba}")
            continue
        for odor in ("odorA", "odorB"):
            a = np.asarray(prot["ab"]["odors"][odor]["binding"], float)
            b = np.asarray(prot["ba"]["odors"][odor]["binding"], float)
            if a.shape != (N_GLOM,) or b.shape != (N_GLOM,) or not np.allclose(a, b, rtol=0, atol=0):
                fail(errors, f"odor identity/vector mismatch across ab/ba for {stem} {odor}")
        conc_ab = float(prot["ab"]["concentration"]["start"])
        conc_ba = float(prot["ba"]["concentration"]["start"])
        conc_idx = float(rows["ab"]["concentration"])
        if not (math.isclose(conc_ab, conc_idx, rel_tol=1e-12) and math.isclose(conc_ba, conc_idx, rel_tol=1e-12)):
            fail(errors, f"protocol concentration mismatch for {stem}")

    # Stale-generator guard: all explicit odor binding vectors should have fixed peak 20.
    peaks = []
    for pp in sorted((data_dir / "protocols").glob("*.json")):
        pj = load_json(pp)
        for odor, spec in pj.get("odors", {}).items():
            if isinstance(spec.get("binding"), list):
                peaks.append((pp.name, odor, float(np.max(np.asarray(spec["binding"], float)))))
    if peaks:
        bad = [(p, o, v) for p, o, v in peaks
               if not math.isclose(v, expected_peak, rel_tol=PEAK_RTOL, abs_tol=PEAK_ATOL)]
        if bad:
            fail(errors, f"odor peak binding not {expected_peak}; stale/mixed generator likely. Examples {bad[:5]}")

    # Noise-source patch sanity.
    or_path = data_dir / "neuron_populations" / "or.json"
    orn_path = data_dir / "neuron_populations" / "orn.json"
    pn_path = data_dir / "neuron_populations" / "pn.json"
    ln_path = data_dir / "neuron_populations" / "ln.json"
    for p in (or_path, orn_path, pn_path, ln_path):
        if not p.exists():
            fail(errors, f"missing neuron population JSON {p.relative_to(data_dir)}")
    if or_path.exists():
        org = load_json(or_path)
        nonzero_d = [(k, v) for k, v in org.get("parameters", {}).items() if k.startswith("D_") and float(v) != 0.0]
        if nonzero_d:
            fail(errors, f"OR temperature noise D_* terms not zeroed: {nonzero_d[:5]}")
    if orn_path.exists():
        noise_expr = load_json(orn_path).get("parameters", {}).get("noise_A")
        if not (isinstance(noise_expr, str) and "orn_noise" in noise_expr and "sqrt" in noise_expr):
            fail(errors, f"ORN noise_A is not driven by simulation orn_noise/dt: {noise_expr!r}")
    if pn_path.exists() and ln_path.exists():
        pn_noise = load_json(pn_path).get("parameters", {}).get("noise_A")
        ln_noise = load_json(ln_path).get("parameters", {}).get("noise_A")
        inferred = "sole-source" if pn_noise == 0.0 and ln_noise == 0.0 else "primary"
        if config != "auto" and config != inferred:
            fail(errors, f"noise config mismatch: inferred {inferred}, expected {config}")
        if inferred == "primary" and not (isinstance(pn_noise, str) and isinstance(ln_noise, str)):
            warn(warnings, f"primary config expected PN/LN baseline noise expressions; got pn={pn_noise!r}, ln={ln_noise!r}")

    return errors, warnings


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("data_dir", help="generated data directory, e.g. ../data_sr")
    ap.add_argument("--expected-peak", type=float, default=EXPECTED_PEAK)
    ap.add_argument("--rho-tol", type=float, default=RHO_TOL)
    ap.add_argument("--expected-runs", type=int, default=None)
    ap.add_argument("--config", choices=("auto", "primary", "sole-source"), default="auto")
    args = ap.parse_args()

    errors, warnings = audit(Path(args.data_dir), args.expected_peak, args.rho_tol,
                             args.expected_runs, args.config)
    for line in warnings:
        print(line)
    for line in errors:
        print(line)
    if errors:
        print(f"\nCONFIG AUDIT: FAIL ({len(errors)} error(s), {len(warnings)} warning(s))")
        sys.exit(1)
    print(f"CONFIG AUDIT: PASS ({len(warnings)} warning(s))")


if __name__ == "__main__":
    main()
