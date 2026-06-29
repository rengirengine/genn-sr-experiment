"""Read simulation outputs into per-trial PN rate vectors and pool conditions.

Each simulation directory holds ``runs/tracked_vars_*.h5`` (PN spikes, one file per
run) and ``events.csv`` (the odor windows). A trial's feature vector is the
per-glomerulus PN firing rate over the steady-state part of an odor window. Sims
that differ only by presentation order (``_ab`` vs ``_ba``) are pooled per condition
so that temporal position is balanced across the two odor classes.

Pooling assumes the glomerular layout is identical across the pooled ``_ab``/``_ba``
sims. That holds only because ``simulation_patched.py`` seeds the protocol's
glomerular shuffle (``random.seed(0)``) the same way for every sim; without that seed
each process draws a different layout and the pooled feature vectors are no longer
comparable.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from constants import N_GLOM, N_PN, PN_PER_GLOM, SETTLE_MS
from naming import condition_stem, order_of

# Counterbalance / completeness enforcement levels, most permissive -> strictest:
#   "all"      -- pool whatever sims are present (NO counterbalance guarantee; debug only;
#                 this reproduces the original unguarded behaviour).
#   "complete" -- both _ab and _ba present (>=1 usable run each); per-order counts may differ.
#   "balanced" -- both orders present AND equal usable runs per order. With trim=True the
#                 larger order is trimmed down to the smaller so the design stays exactly
#                 counterbalanced; with trim=False an unequal condition is rejected.
#   "full"     -- balanced AND each order has exactly `expected` runs (strict completeness).
# A half-counterbalanced cell (only one order) makes the decoder's order removal degenerate
# (held-out AUC can collapse to ~0, not chance), so the science path must never analyse one.
REQUIRE_LEVELS = ("all", "complete", "balanced", "full")


class DatasetError(RuntimeError):
    """Malformed or inconsistent SR output on disk."""


def run_id(run_h5):
    """Numeric run id from ``tracked_vars_<run>.h5``.

    File-system glob order is lexicographic (``..._10`` before ``..._2``), which is
    not the order the simulator wrote the trials in.  Keeping this parser centralised
    prevents subtle trim/pairing bugs when one presentation order has extra runs.
    """
    stem = Path(run_h5).stem
    try:
        return int(stem.rsplit("_", 1)[1])
    except (IndexError, ValueError) as exc:
        raise DatasetError(f"cannot parse run number from {run_h5!s}") from exc


def run_files(sim_dir):
    """Sorted per-run HDF5 files for one simulation directory."""
    runs = Path(sim_dir) / "runs"
    if not runs.is_dir():
        return []
    return sorted(runs.glob("tracked_vars_*.h5"), key=run_id)


def _validated_spikes(spikes):
    """Return a clean ``(n, 2)`` spike array, or raise on corrupt PN data."""
    arr = np.asarray(spikes, float)
    if arr.size == 0:
        return np.zeros((0, 2), float)
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise DatasetError(f"PN spikes must have shape (n, 2), got {arr.shape}")
    if not np.isfinite(arr).all():
        raise DatasetError("PN spikes contain NaN/Inf")
    ids = arr[:, 1]
    if not np.allclose(ids, np.round(ids)):
        raise DatasetError("PN spike ids are not integer-valued")
    bad = (ids < 0) | (ids >= N_PN)
    if bad.any():
        examples = ids[bad][:5].astype(int).tolist()
        raise DatasetError(f"PN spike ids outside [0, {N_PN}): {examples}")
    return arr


def rate_vector(spikes, t0, t1):
    """Per-glomerulus PN firing rate (Hz) over [t0, t1), summing the 5 PNs per glom."""
    if not (np.isfinite(t0) and np.isfinite(t1)) or t1 <= t0:
        raise DatasetError(f"invalid readout window [{t0}, {t1})")
    spikes = _validated_spikes(spikes)
    in_window = (spikes[:, 0] >= t0) & (spikes[:, 0] < t1)
    ids = spikes[in_window, 1].astype(int)
    counts = np.bincount(ids, minlength=N_PN)[:N_PN]
    per_glom = counts.reshape(N_GLOM, PN_PER_GLOM).sum(1)
    return per_glom / (PN_PER_GLOM * (t1 - t0) / 1000.0)


def read_pn_spikes(run_h5):
    """Return the ``(n_spikes, 2)`` ``[t, neuron_id]`` PN spike array for one run file.

    PyTables is imported lazily so this module (and the completeness audit) imports
    without a working HDF5 stack; only the actual spike reads need it. This is the single
    place that knows the on-disk layout, shared by the readout and the acceptance gate.
    """
    try:
        import tables  # lazy: only the spike reads need PyTables / a working HDF5
    except Exception as exc:  # ImportError, or a broken local HDF5 shared library
        raise RuntimeError(
            "reading simulation outputs needs PyTables/HDF5. Run this inside the "
            "BeeGenn image/cluster environment, or fix the local PyTables install."
        ) from exc

    try:
        with tables.open_file(str(run_h5)) as f:
            return _validated_spikes(f.root.pn.spikes[:])
    except Exception as exc:
        raise DatasetError(f"could not read PN spikes from {run_h5!s}: {exc}") from exc


def odor_windows(sim_dir):
    """{odor_name: (t_start + settle, t_end)} from events.csv.

    Returns {} when events.csv is missing (the sim is still running / incomplete),
    so callers skip it gracefully.
    """
    ev_path = Path(sim_dir) / "events.csv"
    if not ev_path.exists():
        return {}
    events = pd.read_csv(ev_path)
    required = {"odor_name", "t_start", "t_end"}
    missing = required - set(events.columns)
    if missing:
        raise DatasetError(f"{ev_path!s} missing columns {sorted(missing)}")
    windows = {}
    for _, row in events.iterrows():
        odor = row["odor_name"]
        t0 = float(row["t_start"]) + SETTLE_MS
        t1 = float(row["t_end"])
        if t1 <= t0:
            raise DatasetError(f"{ev_path!s}: readout window for {odor!r} is empty")
        if odor in windows:
            raise DatasetError(f"{ev_path!s}: duplicate odor window for {odor!r}")
        windows[odor] = (t0, t1)
    return windows


def count_runs(sim_dir):
    """Number of per-run PN spike files in a sim dir (filename count only, no HDF5 read)."""
    return len(run_files(sim_dir))


def usable_runs(sim_dir):
    """Runs that can actually become trials: present h5 files AND an events.csv naming
    both odors. Pure pandas/globbing (no PyTables), so the completeness audit runs on the
    laptop even though reading the vectors needs the cluster image's HDF5 stack."""
    w = odor_windows(sim_dir)
    if "odorA" not in w or "odorB" not in w:
        return 0
    return count_runs(sim_dir)


def collect_vectors(sim_dir, limit=None):
    """Per-trial odorA / odorB PN rate vectors from one sim, keyed by odor identity.

    ``limit`` keeps only the first ``limit`` runs (sorted by filename) so a longer order
    can be trimmed down to its counterbalanced partner without breaking the per-run A/B
    pairing. PyTables is imported lazily so the rest of this module (the completeness
    audit) imports and runs without an HDF5 build.
    """
    sim_dir = Path(sim_dir)
    windows = odor_windows(sim_dir)
    if "odorA" not in windows or "odorB" not in windows:
        return [], []
    xa, xb = [], []
    files = run_files(sim_dir)
    if limit is not None:
        files = files[:limit]
    for h5 in files:
        spikes = read_pn_spikes(h5)
        xa.append(rate_vector(spikes, *windows["odorA"]))
        xb.append(rate_vector(spikes, *windows["odorB"]))
    return xa, xb


def _condition_groups(index_df):
    """Yield (condition_stem, group_rows) pooling sims that differ only by _ab/_ba."""
    df = index_df.copy()
    df["group"] = df["sim"].map(condition_stem)
    for name, grp in df.groupby("group", sort=False):
        yield name, grp


def _gate(na, nb, require, trim, expected):
    """Apply the counterbalance/completeness policy to one condition.

    ``na``/``nb`` are the usable run counts of the _ab/_ba orders. Returns
    ``(accept, keep_ab, keep_ba, reason)``: whether to analyse the cell, how many runs of
    each order to keep (trimmed for balance), and a human-readable reason.
    """
    if require not in REQUIRE_LEVELS:
        raise ValueError(f"require must be one of {REQUIRE_LEVELS}, got {require!r}")
    if require == "all":
        if na + nb == 0:
            return False, 0, 0, "no usable runs"
        return True, na, nb, "pooled (no counterbalance check)"
    if na == 0 or nb == 0:
        return False, 0, 0, f"missing order (ab={na}, ba={nb})"
    if require == "complete":
        return True, na, nb, f"both orders present (ab={na}, ba={nb})"
    if require == "balanced":
        if na == nb:
            return True, na, nb, f"balanced ({na}/order)"
        if trim:
            m = min(na, nb)
            return True, m, m, f"trimmed {na}/{nb} -> {m}/order"
        return False, 0, 0, f"unequal counts (ab={na}, ba={nb}); enable trim to salvage"
    # require == "full"
    if expected is None:
        return False, 0, 0, "full requires an expected run count"
    if na == expected and nb == expected:
        return True, na, nb, f"full ({expected}/order)"
    return False, 0, 0, f"short of expected {expected} (ab={na}, ba={nb})"


def infer_expected_runs(outputs, index_df):
    """Most common nonzero per-order usable-run count across all sims (the apparent
    intended n_runs). Used as the ``full`` reference when none is given explicitly; ties
    break toward the larger count."""
    outputs = Path(outputs)
    counts = []
    for _, grp in _condition_groups(index_df):
        for _, row in grp.iterrows():
            n = usable_runs(outputs / row["sim"])
            if n > 0:
                counts.append(n)
    if not counts:
        return None
    vals, freq = np.unique(counts, return_counts=True)
    return int(vals[freq == freq.max()].max())


def condition_report(outputs, index_df, require="balanced", trim=True, expected_runs=None):
    """Per-condition completeness/counterbalance audit (no HDF5 reads).

    Returns a DataFrame with the usable run counts per order, the policy flags
    (complete / balanced / full), how many runs would be kept, and the accept/skip
    decision + reason under (require, trim, expected_runs). Drives the analysis gate and
    the printed "which cells were dropped and why" table.
    """
    outputs = Path(outputs)
    expected = expected_runs if expected_runs is not None else (
        infer_expected_runs(outputs, index_df) if require == "full" else None)
    rows = []
    for name, grp in _condition_groups(index_df):
        per = {"ab": 0, "ba": 0, "na": 0}
        for _, row in grp.iterrows():
            per[order_of(row["sim"])] = usable_runs(outputs / row["sim"])
        na, nb = per["ab"], per["ba"]
        if na == 0 and nb == 0 and per["na"] > 0:   # un-suffixed single-order sim
            na = per["na"]
        complete = na > 0 and nb > 0
        balanced = complete and na == nb
        full = balanced and expected is not None and na == expected
        accept, keep_ab, keep_ba, reason = _gate(na, nb, require, trim, expected)
        rows.append(dict(condition=name, n_ab=na, n_ba=nb, expected=expected,
                         complete=complete, balanced=balanced, full=full,
                         keep_ab=keep_ab, keep_ba=keep_ba,
                         n_per_class=(keep_ab + keep_ba) if accept else 0,
                         accept=accept, reason=reason))
    return pd.DataFrame(rows)


def iter_conditions(outputs, index_df, require="all", trim=True, expected_runs=None):
    """Yield ``(name, meta, xa, xb, pos_a, pos_b)`` per condition, pooling _ab/_ba.

    Sims whose names differ only by a trailing ``_ab``/``_ba`` are the same condition with
    the odor order swapped, so their per-odor windows are combined and each trial keeps its
    presentation position ('first'/'second') for the decoder's order removal. ``meta`` is
    the index row of the (preferentially _ab) present sim (carries rho / noise / conc).

    ``require`` enforces the counterbalance/completeness policy (see ``REQUIRE_LEVELS``):
    conditions that fail are skipped so the decoder never sees a half-counterbalanced cell.
    ``require="all"`` reproduces the original unguarded pooling. With ``require="full"`` and
    no ``expected_runs``, the expected per-order count is inferred as the dataset mode.
    """
    outputs = Path(outputs)
    expected = expected_runs if expected_runs is not None else (
        infer_expected_runs(outputs, index_df) if require == "full" else None)
    for name, grp in _condition_groups(index_df):
        sims = {}
        for _, row in grp.iterrows():
            sims[order_of(row["sim"])] = (outputs / row["sim"], row)
        if "ab" not in sims and "ba" not in sims and "na" in sims:
            sims["ab"] = sims["na"]          # treat an un-suffixed single sim as _ab order
        na = usable_runs(sims["ab"][0]) if "ab" in sims else 0
        nb = usable_runs(sims["ba"][0]) if "ba" in sims else 0
        accept, keep_ab, keep_ba, _reason = _gate(na, nb, require, trim, expected)
        if not accept:
            continue
        meta = sims.get("ab", sims.get("ba"))[1]
        xa, xb, pos_a, pos_b = [], [], [], []
        for order, keep in (("ab", keep_ab), ("ba", keep_ba)):
            if order not in sims or keep <= 0:
                continue
            va, vb = collect_vectors(sims[order][0], limit=keep)
            a_first = order != "ba"
            xa += va
            xb += vb
            pos_a += ["first" if a_first else "second"] * len(va)
            pos_b += ["second" if a_first else "first"] * len(vb)
        if xa and xb:
            yield name, meta, xa, xb, pos_a, pos_b


def _audit_cli():
    """`python3 dataset.py audit ...` — print the completeness/counterbalance table."""
    import argparse

    ap = argparse.ArgumentParser(description="Completeness / counterbalance audit")
    ap.add_argument("--outputs", default="outputs")
    ap.add_argument("--index", default="../data_sr/sim_index.csv")
    ap.add_argument("--require", default="balanced", choices=REQUIRE_LEVELS)
    ap.add_argument("--expected-runs", type=int, default=None)
    ap.add_argument("--no-trim-balance", action="store_false", dest="trim")
    args = ap.parse_args()
    index_df = pd.read_csv(args.index)
    rep = condition_report(args.outputs, index_df, require=args.require, trim=args.trim,
                           expected_runs=args.expected_runs)
    with pd.option_context("display.max_rows", None, "display.width", 200):
        print(rep.to_string(index=False))
    n_drop = int((~rep["accept"]).sum())
    print(f"\n{len(rep)} conditions, {n_drop} dropped, {len(rep) - n_drop} kept "
          f"(require={args.require}, trim={args.trim}).")


if __name__ == "__main__":
    _audit_cli()
