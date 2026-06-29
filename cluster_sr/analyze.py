#!/usr/bin/env python3
"""Discriminate odorA vs odorB from PN spikes across the SR sweep.

The readout is PAIRED. Each run presents both odor windows under one membrane-noise
realization, so odorA[i] and odorB[i] share a large per-run excitability state; an
unpaired matched filter cannot see that nuisance and its held-out AUC inverts below
chance (it does so even on orthogonal odors that are trivially discriminable — see the
``discrimination`` module header). So the headline metric is the within-run paired AUC
(``discriminate_paired``): odorA−odorB is differenced within each run to cancel the
shared state, and the held-out difference projections are scored against their sign-flip
null. It is bounded in [0,1]; its chance level is the EMPIRICAL sign-flip null (≈0.5, mildly
higher under a shared within-run state — Combrisson & Jerbi 2015), written per condition as
``auc_null`` with the sign-flip p-value ``p_paired``, so "above chance" is judged against
that, not a hard 0.5. It is immune both to the pairing and to firing rate rising with the
injected noise. The unpaired AUC is still computed and written as a diagnostic column
(``auc_unpaired``) so the inversion is visible, not hidden.

For each condition (sims pooled across the ``_ab``/``_ba`` presentation orders) this
writes one row per condition to ``<out>.csv`` — paired AUC / paired d' with a bootstrap
CI on the paired AUC, the diagnostic unpaired AUC, and the empirical output similarity
(correlation of the mean PN patterns the readout faces). ``<out>.png`` is the headline
figure: paired AUC vs ORN noise, one panel per concentration and one line per similarity,
with error bands giving the standard error across odor pairs (the generalization spread).
Figures are written as high-resolution PNG plus vector PDF. ``<out>_collapse.png`` /
``.pdf`` / ``.csv`` are descriptive: each condition's raw peak-minus-baseline
noise benefit against its zero-noise discriminability. Because "peak" is selected after
scanning noise levels, that raw benefit is biased upward under a flat curve and is not a
significance test by itself.

Three tests run alongside the sweep, from weakest to strongest claim:
  * a **completeness / counterbalance gate** (``--require``) drops any condition that is
    not properly counterbalanced before it ever reaches the decoder — a half-counterbalanced
    cell (only ``_ab`` or only ``_ba``) makes the order removal degenerate and is *invalid*,
    not merely noisy. The per-condition audit is written to ``<out>_completeness.csv``.
  * a **directional noise-benefit test** (secondary; ``<out>_benefit_pooled.csv``; raw
    per-pair descriptors in ``<out>_benefit.csv``) — a pair-level maxT sign-flip that asks only
    whether *some* noise level beats A=0. A monotone "more noise is better" curve passes it, so
    it is noise-enabled detection, not SR-specific.
  * the **PRIMARY stochastic-resonance test** (``<out>_sr_test.csv``) — the SR claim is
    rise-*then-fall*, so this tests the inverted-U directly: its statistic is positive only when
    an interior noise level beats BOTH the A=0 and A_max ends, under a within-pair noise-label
    permutation null. It runs per (rho, concentration) cell with a Benjamini-Hochberg FDR across
    the family, and one pre-specified cell (``--primary-rho``/``--primary-conc``) is the single
    confirmatory endpoint reported on its raw p-value.

Runs inside the BeeGenn image on the cluster (it needs PyTables for the HDF5 reads);
the local venv has neither PyTables nor the simulation outputs.
"""

import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from plot_style import save_publication_figure, sci_label, set_publication_style

# The decoder/metrics and the output readers live in their own modules; re-export the
# names so the one-liners in the decisions log (`import analyze as A; A.rate_vector(...)`)
# keep working against this driver.
from discrimination import (  # noqa: F401
    auc, bh_fdr, cross_val, cv_projection_scores, d_prime, discriminate,
    discriminate_paired, error_rate, matched_filter, maxT_noise_benefit_test,
    paired_differences, signflip_auc_p, sr_shape_test)
from dataset import (  # noqa: F401
    N_GLOM, N_PN, PN_PER_GLOM, SETTLE_MS,
    collect_vectors, condition_report, iter_conditions, odor_windows, rate_vector)

# Public re-export surface. ``condition_report`` / ``iter_conditions`` are used by the
# driver below; the rest are re-exported only so ``import analyze as A; A.rate_vector(...)``
# (the decisions-log and ad-hoc cluster one-liners) keeps working. Declaring them here also
# documents the surface and keeps static checkers from flagging the intentional re-exports.
__all__ = [
    "auc", "bh_fdr", "cross_val", "cv_projection_scores", "d_prime", "discriminate",
    "discriminate_paired", "error_rate", "matched_filter", "maxT_noise_benefit_test",
    "paired_differences", "signflip_auc_p", "sr_shape_test",
    "N_GLOM", "N_PN", "PN_PER_GLOM", "SETTLE_MS",
    "collect_vectors", "condition_report", "iter_conditions", "odor_windows", "rate_vector",
]


def safe_corr(a, b):
    """Pearson correlation without RuntimeWarnings on silent/constant patterns."""
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    if a.shape != b.shape or a.size == 0:
        return float("nan")
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        return float("nan")
    if a.std() == 0 or b.std() == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def plot_sweep(df, out):
    """Headline figure: paired AUC vs noise, one panel per concentration, one line per similarity.

    The ``auc`` column is the within-run paired AUC (``discriminate_paired``); the unpaired
    AUC is invalid under this paired design (it inverts below chance) and is kept only as a
    diagnostic CSV column. Bands are the standard error of paired AUC *across odor pairs* —
    the generalization spread of the effect over odor identity (the per-condition bootstrap
    CIs are kept in the CSV). seaborn aggregates the per-pair rows; with a single
    concentration or a single pair it degrades to one panel / no band.

    The chance reference is the EMPIRICAL sign-flip null (``auc_null``), drawn per panel as the
    median across that panel's conditions, because the paired AUC's null floor sits slightly
    above the theoretical 0.5 under a shared within-run state (Combrisson & Jerbi 2015); the
    faint dotted 0.5 line is kept only for orientation.
    """
    plot_df = df[~df["sim"].str.contains("calib")].copy()
    if plot_df.empty:
        return []
    plot_df["similarity"] = plot_df["rho_target"].map(lambda r: rf"$\rho\approx{r:.2f}$")
    plot_df["concentration"] = plot_df["conc"].map(lambda c: "c = " + sci_label(c))
    multi_conc = plot_df["conc"].nunique() > 1
    hue_order = [rf"$\rho\approx{r:.2f}$" for r in sorted(plot_df["rho_target"].unique())]
    col_order = ["c = " + sci_label(c) for c in sorted(plot_df["conc"].unique())] if multi_conc else None

    set_publication_style()
    g = sns.relplot(
        data=plot_df, x="noise", y="auc", hue="similarity", hue_order=hue_order,
        col="concentration" if multi_conc else None, col_order=col_order,
        kind="line", marker="o", errorbar="se", palette="viridis_r",
        height=3.8, aspect=1.08, facet_kws=dict(sharey=True),
    )
    if multi_conc:
        g.set_titles("{col_name}")

    def _emp_chance(sub):                                    # empirical sign-flip floor
        v = sub["auc_null"].median() if "auc_null" in sub.columns and len(sub) else float("nan")
        return float(v) if np.isfinite(v) else 0.5
    if multi_conc:                                           # per-panel empirical chance
        for label, ax in g.axes_dict.items():
            ax.axhline(0.5, color="0.85", lw=1, ls=":")                       # theoretical 0.5
            ax.axhline(_emp_chance(plot_df[plot_df["concentration"] == label]),
                       color="0.6", lw=1, ls="--")                           # empirical chance
    else:
        ax = g.axes.flat[0]
        ax.axhline(0.5, color="0.85", lw=1, ls=":")
        ax.axhline(_emp_chance(plot_df), color="0.6", lw=1, ls="--")
    ymin = min(0.45, float(plot_df["auc"].min()) - 0.03)     # don't clip a sub-chance dip
    g.set(ylim=(ymin, 1.02), xlabel="ORN noise amplitude $A$",
          ylabel="paired ROC area (within-run AUC)")
    if g.legend is not None:
        g.legend.set_title("similarity")
    g.figure.suptitle("Paired odor discrimination vs injected ORN noise", y=1.02)
    written = save_publication_figure(g.figure, f"{out}.png")
    plt.close(g.figure)
    return written


def plot_collapse(df, out):
    """Descriptive collapse figure: raw noise benefit vs baseline discriminability.

    One point per (pair, similarity, concentration) condition: x is its AUC at A=0, y is
    its peak AUC minus that baseline. Because the peak is chosen after scanning noise, this
    is a visualization / collapse diagnostic, not the significance test. If conditions made
    hard by *similarity* (colour) and by *low concentration* (marker) trace the same curve,
    that supports the input-discriminability interpretation (sr_similarity.md §5). Also
    writes ``<out>_collapse.csv`` with the per-condition baseline, benefit and A*.
    """
    plot_df = df[~df["sim"].str.contains("calib")]
    if plot_df.empty:
        return []
    recs = []
    for (pair, rt, c), g in plot_df.groupby(["pair", "rho_target", "conc"]):
        g = g.sort_values("noise")
        if g["noise"].min() > 0 or len(g) < 2:       # need an A=0 baseline and a sweep
            continue
        base = g.iloc[0]["auc"]
        recs.append(dict(pair=pair, rho_target=rt, conc=c, baseline=base,
                         benefit=g["auc"].max() - base, a_opt=g.loc[g["auc"].idxmax(), "noise"]))
    cdf = pd.DataFrame(recs)
    if len(cdf) < 2:
        return []
    cdf.to_csv(f"{out}_collapse.csv", index=False)
    cdf["similarity"] = cdf["rho_target"].map(lambda r: rf"$\rho\approx{r:.2f}$")
    cdf["concentration"] = cdf["conc"].map(lambda c: "c = " + sci_label(c))

    set_publication_style()
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    if cdf["baseline"].nunique() >= 2:               # model-free guide curve (no statsmodels dep)
        edges = np.linspace(cdf["baseline"].min(), cdf["baseline"].max(), 7)
        binned = (cdf.assign(_b=pd.cut(cdf["baseline"], edges, include_lowest=True))
                     .groupby("_b", observed=True)
                     .agg(x=("baseline", "mean"), y=("benefit", "mean")).dropna())
        ax.plot(binned["x"], binned["y"], color="0.4", lw=1.6, ls="--", zorder=1, label="binned mean")
    sns.scatterplot(data=cdf, x="baseline", y="benefit", hue="similarity", style="concentration",
                    palette="viridis_r", s=70, ax=ax, zorder=2,
                    hue_order=[rf"$\rho\approx{r:.2f}$" for r in sorted(cdf["rho_target"].unique())],
                    style_order=["c = " + sci_label(c) for c in sorted(cdf["conc"].unique())])
    ax.axhline(0, color="0.75", lw=1, ls=":", zorder=0)
    ax.set(xlabel="baseline discriminability  (paired AUC at $A=0$)",
           ylabel="noise benefit  (peak paired AUC − baseline)",
           title="SR collapse: noise benefit vs input discriminability")
    ax.legend(frameon=False, fontsize=8, loc="upper left",
              bbox_to_anchor=(1.02, 1.0), borderaxespad=0.0)
    sns.despine(fig)
    fig.tight_layout()
    written = save_publication_figure(fig, f"{out}_collapse.png")
    plt.close(fig)
    return written


def noise_benefit_table(df, n_perm=10000, seed=0):
    """Descriptive per-pair benefits + the SECONDARY pair-level maxT significance test.

    ``<out>_benefit.csv`` reports the intuitive per-pair raw quantity
    ``max_A AUC(A) - AUC(A=0)`` (useful for plotting / sanity checks, but biased upward by
    the max operation). ``<out>_benefit_pooled.csv`` is the secondary, directional inference:
    for every
    (ρ, concentration) group it runs :func:`maxT_noise_benefit_test`, which treats odor pairs
    as independent replicates and recomputes the best-noise selection inside an exact/random
    sign-flip null. That is the p-value to cite for "noise improves discrimination".
    The PRIMARY SR endpoint is the inverted-U :func:`sr_shape_test` (``<out>_sr_test.csv``).
    """
    plot_df = df[~df["sim"].str.contains("calib")].copy()
    per_rows = []
    for (pair, rt, c), g in plot_df.groupby(["pair", "rho_target", "conc"]):
        g = g.sort_values("noise")
        if len(g) < 2:
            continue
        base_i = g["noise"].idxmin()
        base = float(g.loc[base_i, "auc"])
        peak_i = g["auc"].idxmax()
        per_rows.append(dict(pair=pair, rho_target=rt, conc=c,
                             baseline_auc=base, peak_auc=float(g.loc[peak_i, "auc"]),
                             a_opt=float(g.loc[peak_i, "noise"]),
                             benefit=float(g.loc[peak_i, "auc"] - base),
                             n_levels=int(len(g))))

    pooled_rows = []
    for (rt, c), g in plot_df.groupby(["rho_target", "conc"]):
        res = maxT_noise_benefit_test(g["pair"], g["noise"], g["auc"],
                                      n_perm=n_perm, rng=np.random.default_rng(seed))
        if res is None:
            continue
        pooled_rows.append(dict(rho_target=rt, conc=c, n_pairs=res["n_pairs"],
                                n_noise=res["n_noise"], baseline_auc=res["baseline_auc"],
                                peak_auc=res["peak_auc"], a_opt=res["a_opt"],
                                mean_benefit=res["mean_benefit"],
                                p_value=res["p_value"], exact=res["exact"],
                                n_perm=res["n_perm"], null_mean=res["null_mean"],
                                null_95=res["null_95"]))

    per_df = pd.DataFrame(per_rows).sort_values(["conc", "rho_target", "pair"]) \
        if per_rows else pd.DataFrame()
    pooled_df = pd.DataFrame(pooled_rows).sort_values(["conc", "rho_target"]) \
        if pooled_rows else pd.DataFrame()
    return per_df, pooled_df


def sr_shape_table(df, n_perm=20000, seed=0, primary_rho=None, primary_conc=None):
    """Per-(rho, concentration) STOCHASTIC-RESONANCE (inverted-U) test, FDR-controlled.

    Stochastic resonance is rise-*then-fall* in noise, not merely "noise helps" (a monotone
    rise is noise-enabled detection, not SR). For each (rho, concentration) cell this runs
    :func:`sr_shape_test` over the odor pairs -- a permutation test whose statistic is positive
    only when an interior noise level beats BOTH the A=0 and the A_max ends -- then
    Benjamini-Hochberg-adjusts the p-values across the family of cells (so "significant in a
    cell" accounts for having scanned them all). One cell is the pre-specified PRIMARY endpoint
    (default: lowest concentration x hardest/highest rho, where a sub-threshold weak-signal SR is
    most expected); its RAW p-value is the single confirmatory test, the rest are exploratory and
    read against their FDR q-value.
    """
    plot_df = df[~df["sim"].str.contains("calib")].copy()
    rhos = sorted(plot_df["rho_target"].unique())
    concs = sorted(plot_df["conc"].unique())
    primary_rho = rhos[-1] if primary_rho is None else primary_rho
    primary_conc = concs[0] if primary_conc is None else primary_conc
    rows = []
    for (rt, c), g in plot_df.groupby(["rho_target", "conc"]):
        res = sr_shape_test(g["pair"], g["noise"], g["auc"],
                            n_perm=n_perm, rng=np.random.default_rng(seed))
        if res is None:
            continue
        rows.append(dict(rho_target=rt, conc=c, n_pairs=res["n_pairs"], n_noise=res["n_noise"],
                         a_opt=res["a_opt"], baseline_auc=res["baseline_auc"],
                         peak_auc=res["peak_auc"], max_noise_auc=res["max_noise_auc"],
                         rise=res["rise"], fall=res["fall"], sr_stat=res["sr_stat"],
                         p_value=res["p_value"], n_perm=res["n_perm"],
                         primary=(abs(rt - primary_rho) < 1e-9 and abs(c - primary_conc) < 1e-12)))
    if not rows:
        return pd.DataFrame()
    out = pd.DataFrame(rows).sort_values(["conc", "rho_target"]).reset_index(drop=True)
    out["q_value"] = bh_fdr(out["p_value"].to_numpy())          # FDR across the family of cells
    return out


def format_condition_line(row):
    """Return the readable one-line summary printed live for each analysed condition.

    Kept as a pure function so the wording can be eyeballed and unit-tested without the
    cluster outputs. It reads the row dict the sweep just assembled and changes no numbers.
    """
    flag = "  significant" if row["p_paired"] < 0.05 else ""
    return (f"{row['sim']:>20}  rho {row['rho']}  A {row['noise']}  "
            f"paired AUC {row['auc']:.2f} [{row['auc_lo']:.2f}, {row['auc_hi']:.2f}]  "
            f"chance {row['auc_null']:.2f}  p {row['p_paired']:.3f}{flag}  "
            f"d' {row['dprime']:.2f}  unpaired {row['auc_unpaired']:.2f}  "
            f"n {int(row['n_trials'])}")


def format_benefit_reports(per_df, pooled_df):
    """Return the text lines for the per-pair descriptors and the pooled directional test.

    Returning a list of lines keeps the rendering separate from the printing, so a caller
    can test the wording or redirect it. The numbers and column widths match the CSVs.
    """
    lines = []
    if not per_df.empty:
        lines.append("")
        lines.append("Per-pair noise-benefit descriptors. Each value is a raw peak minus "
                     "baseline, not a p-value.")
        lines.append(f"{'rho':>5} {'c':>8} {'pair':>4}  {'base':>5} {'peak':>5} {'A*':>4} "
                     f"{'benefit':>7}")
        for _, r in per_df.iterrows():
            lines.append(f"{r['rho_target']:>5.2f} {r['conc']:>8.0e} {int(r['pair']):>4}  "
                         f"{r['baseline_auc']:>5.2f} {r['peak_auc']:>5.2f} {r['a_opt']:>4.1f} "
                         f"{r['benefit']:>7.3f}")
    if not pooled_df.empty:
        lines.append("")
        lines.append("Directional noise-benefit test, the secondary check. This pair-level maxT "
                     "sign-flip asks only whether some noise level beats A=0.")
        lines.append("A monotone rise also passes it, so it is not specific to stochastic "
                     "resonance.")
        lines.append("Rows marked * reach p below 0.05.")
        lines.append(f"{'rho':>5} {'c':>8} {'npr':>3} {'nA':>3}  {'base':>5} {'peak':>5} "
                     f"{'A*':>4} {'meanben':>7} {'p':>6}  method")
        for _, r in pooled_df.iterrows():
            mark = "*" if r["p_value"] < 0.05 else " "
            method = f"{'exact' if r['exact'] else 'random'} {int(r['n_perm'])}"
            lines.append(f"{r['rho_target']:>5.2f} {r['conc']:>8.0e} {int(r['n_pairs']):>3} "
                         f"{int(r['n_noise']):>3}  {r['baseline_auc']:>5.2f} "
                         f"{r['peak_auc']:>5.2f} {r['a_opt']:>4.1f} {r['mean_benefit']:>7.3f} "
                         f"{r['p_value']:>6.3f}{mark}  {method}")
    return lines


def format_sr_report(sr_df):
    """Return the text lines for the primary stochastic-resonance table and its verdict."""
    lines = ["",
             "Primary stochastic-resonance test. This is an inverted-U, rise-then-fall "
             "permutation test.",
             "Noise has to beat both the quiet end at A=0 and the loud end at A_max to count "
             "as SR. The q column is the FDR across cells.",
             "Rows marked * reach p below 0.05.",
             f"{'rho':>5} {'c':>8} {'npr':>3} {'A*':>4}  {'base':>5} {'peak':>5} {'loud':>5} "
             f"{'rise':>6} {'fall':>6} {'p':>6} {'q_fdr':>6}"]
    for _, r in sr_df.iterrows():
        mark = "*" if r["p_value"] < 0.05 else " "
        tag = "  primary cell" if r["primary"] else ""
        lines.append(f"{r['rho_target']:>5.2f} {r['conc']:>8.0e} {int(r['n_pairs']):>3} "
                     f"{r['a_opt']:>4.1f}  {r['baseline_auc']:>5.2f} {r['peak_auc']:>5.2f} "
                     f"{r['max_noise_auc']:>5.2f} {r['rise']:>+6.3f} {r['fall']:>+6.3f} "
                     f"{r['p_value']:>6.3f} {r['q_value']:>6.3f}{mark}{tag}")
    prim = sr_df[sr_df["primary"]]
    if not prim.empty:
        pr = prim.iloc[0]
        verdict = "SR detected" if pr["p_value"] < 0.05 else "no SR"
        lines.append("")
        lines.append(f"Confirmatory endpoint, pre-specified at rho={pr['rho_target']:.2f} and "
                     f"c={pr['conc']:.0e}. The inverted-U p-value is {pr['p_value']:.3f}, which "
                     f"reads as {verdict}.")
        lines.append("The remaining cells are exploratory, so judge them against q_fdr rather "
                     "than the raw p.")
    return lines


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--outputs", default="outputs", help="folder of <sim>/ result dirs")
    ap.add_argument("--index", default="data_sr/sim_index.csv")
    ap.add_argument("--out", default="sr_result", help="output basename")
    ap.add_argument("--require", default="balanced",
                    choices=("all", "complete", "balanced", "full"),
                    help="counterbalance and completeness gate. 'complete' needs both _ab and "
                         "_ba. 'balanced', the default, also equalizes the per-order run counts. "
                         "'full' demands the expected run count per order. 'all' disables the "
                         "check and is for debugging only.")
    ap.add_argument("--no-trim-balance", action="store_false", dest="trim",
                    help="reject (instead of trim) conditions with unequal _ab/_ba run counts")
    ap.add_argument("--expected-runs", type=int, default=None,
                    help="per-order run count required by --require full (default: inferred mode)")
    ap.add_argument("--n-perm", type=int, default=10000,
                    help="random sign-flip permutations for the maxT noise-benefit test "
                         "(ignored when the exact 2^n-pair test is feasible)")
    ap.add_argument("--primary-rho", type=float, default=None,
                    help="pre-specified PRIMARY SR endpoint: target rho "
                         "(default: hardest/highest rho present)")
    ap.add_argument("--primary-conc", type=float, default=None,
                    help="pre-specified PRIMARY SR endpoint: concentration "
                         "(default: lowest concentration present)")
    args = ap.parse_args()

    index = pd.read_csv(args.index)

    # ---- completeness / counterbalance gate (runs before any HDF5 read) -----------------
    report = condition_report(args.outputs, index, require=args.require, trim=args.trim,
                              expected_runs=args.expected_runs)
    report.to_csv(f"{args.out}_completeness.csv", index=False)
    dropped = report[~report["accept"]]
    n_keep = int(report["accept"].sum())
    print(f"Completeness gate with require={args.require} and trim={args.trim}. "
          f"{n_keep} of {len(report)} conditions are analysable and {len(dropped)} were dropped.")
    for _, r in dropped.iterrows():
        print(f"  DROP {r['condition']:>20}  {r['reason']}")
    if n_keep == 0:
        print("No conditions pass the completeness gate, so there is nothing to analyse.")
        return

    rows = []
    for name, meta, xa, xb, pos_a, pos_b in iter_conditions(
            args.outputs, index, require=args.require, trim=args.trim,
            expected_runs=args.expected_runs):
        try:
            res = discriminate_paired(xa, xb, pos_a)          # paired = correct readout here
            unp = discriminate(xa, xb, pos_a, pos_b, ci=False)  # diagnostic only (inverts)
        except Exception as e:           # one degenerate condition must not kill the sweep
            print(f"{name:>20}  skipped ({type(e).__name__}: {e})")
            continue
        if res is None:
            continue
        pauc, dp, lo, hi, n, p_paired, auc_null = res
        auc_unpaired = float(unp[2]) if unp is not None else float("nan")
        # Empirical output similarity: how alike the mean PN patterns for A and B are
        # (the realized difficulty the readout faces, vs the nominal input similarity).
        mean_a, mean_b = np.array(xa).mean(0), np.array(xb).mean(0)
        pn_corr = safe_corr(mean_a, mean_b)
        rows.append(dict(sim=name, pair=meta["pair"], rho_target=meta["rho_target"],
                         rho=meta["rho_realized"], cos=meta.get("cos_realized", float("nan")),
                         noise=meta["orn_noise"], conc=meta.get("concentration", float("nan")),
                         n_trials=n, dprime=dp, auc=pauc, auc_lo=lo, auc_hi=hi,
                         auc_null=auc_null, p_paired=p_paired,
                         auc_unpaired=auc_unpaired, pn_corr=pn_corr))
        print(format_condition_line(rows[-1]))      # rows[-1] is the dict just appended above

    if not rows:
        print(f"No completed simulations were found under {args.outputs}.")
        return

    df = pd.DataFrame(rows)
    df.to_csv(f"{args.out}.csv", index=False)
    figure_outs = []
    figure_outs.extend(plot_sweep(df, args.out))
    figure_outs.extend(plot_collapse(df, args.out))

    # ---- selection-corrected noise-benefit test (accounts for choosing the peak A) ------
    per_df, pooled_df = noise_benefit_table(df, n_perm=args.n_perm)
    if not per_df.empty:
        per_df.to_csv(f"{args.out}_benefit.csv", index=False)
    if not pooled_df.empty:
        pooled_df.to_csv(f"{args.out}_benefit_pooled.csv", index=False)
    for line in format_benefit_reports(per_df, pooled_df):
        print(line)

    # ---- PRIMARY stochastic-resonance test: inverted-U shape, FDR-controlled ------------
    sr_df = sr_shape_table(df, n_perm=args.n_perm, primary_rho=args.primary_rho,
                           primary_conc=args.primary_conc)
    if not sr_df.empty:
        sr_df.to_csv(f"{args.out}_sr_test.csv", index=False)
        for line in format_sr_report(sr_df):
            print(line)

    outs = [f"{args.out}.csv", *[str(p) for p in figure_outs],
            f"{args.out}_completeness.csv"]
    if not per_df.empty:
        outs.append(f"{args.out}_benefit.csv")
    if not pooled_df.empty:
        outs.append(f"{args.out}_benefit_pooled.csv")
    if not sr_df.empty:
        outs.append(f"{args.out}_sr_test.csv")
    print("\nWrote " + ", ".join(outs) + ".")


if __name__ == "__main__":
    main()
