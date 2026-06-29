# Final-run freeze checklist

Use this before the headline matrix and again before final analysis. The point is simple. Pick the endpoint before seeing the result, freeze the inputs, freeze the analysis files, then live with the answer.

This checklist does not change Fantoni's BeeGenn model. It only protects the thesis result from endpoint drift.

## 1. Declare the confirmatory endpoint

Fill this in before looking at the headline output.

- Data config directory =
- Output directory =
- Primary metric = `paired AUC` from `discriminate_paired`
- Primary significance test = `sr_shape_test` inverted-U test
- Primary rho =
- Primary concentration =
- Noise grid =
- Number of odor pairs =
- Runs per order =
- Completeness rule = `--require full --expected-runs 20` for the headline matrix
- Exclusion rule = incomplete or non-counterbalanced cells are dropped before HDF5 read

Anything not written here before analysis is exploratory.

For the canonical headline matrix, the planned confirmatory cell is `rho=0.99` and `concentration=1e-6`.

## 2. Freeze generated configs

Run from repo root or adjust paths. Use the local Python that has NumPy.

```bash
sandbox/.venv/bin/python cluster_sr/manifest.py data_sr --out data_sr.manifest
sandbox/.venv/bin/python cluster_sr/audit_config.py data_sr --expected-runs 20 --config primary
```

Keep `data_sr.manifest` with the result. If `data_sr` is regenerated, compare before reusing outputs.

```bash
sandbox/.venv/bin/python cluster_sr/manifest.py data_sr --compare data_sr.manifest
```

Only an identical manifest result means the configs match byte for byte. If it differs, do not mix outputs unless the difference is understood and written down.

## 3. Freeze analysis files

Run from `cluster_sr/` before upload.

```bash
find . -maxdepth 1 -type f \( -name '*.py' -o -name '*.pbs' -o -name '*.sh' -o -name '*.md' \) \
  -print0 | LC_ALL=C sort -z | xargs -0 shasum -a 256 > ../cluster_sr_analysis.sha256
```

`LC_ALL=C` is intentional. It makes macOS and Linux sort file names the same way.

After upload, repeat the same command on the cluster.

```bash
find . -maxdepth 1 -type f \( -name '*.py' -o -name '*.pbs' -o -name '*.sh' -o -name '*.md' \) \
  -print0 | LC_ALL=C sort -z | xargs -0 shasum -a 256 > ../cluster_sr_analysis.cluster.sha256

diff -u ../cluster_sr_analysis.sha256 ../cluster_sr_analysis.cluster.sha256
```

The diff should be empty. If you compare old hash files, normalize first.

```bash
diff <(LC_ALL=C sort a.sha256) <(LC_ALL=C sort b.sha256)
```

## 4. Run local gates

Run before upload.

```bash
cd cluster_sr
./run_local_checks.sh ../data_sr
```

This covers syntax, generator determinism, config audit, synthetic HDF5 pooling, the independent paired-readout check, and synthetic validation.

It does not prove the GeNN model did what we intend. Stage 0 does that.

## 5. Run cluster gates

Use the image on the cluster. The login Python can miss NumPy and PyTables.

```bash
cd ~/genn-sr/cluster_sr
RT=$(command -v apptainer)
"$RT" exec beegenn_sleep.sif python3 manifest.py ../data_sr --compare ../data_sr.manifest
"$RT" exec beegenn_sleep.sif python3 audit_config.py ../data_sr --expected-runs 20 --config primary
```

Before trusting headline outputs, verify these facts.

- Stage 0 printed a passing acceptance line.
- Every simulation has the expected number of `tracked_vars_*.h5` files.
- Both `_ab` and `_ba` exist for every condition.
- ORN to PN and ORN to LN fingerprints are stable across runs in the acceptance gate.
- PN spike trains still differ across runs.
- Same-odor controls stay near chance.

## 6. Interpret without moving the target

If the primary endpoint is not significant, report that as the confirmatory result.

Do not move the endpoint to another rho, concentration, or noise range after seeing the matrix.

If a real bug is found after freeze, fix it once, document it in `../sr_decisions_log.md`, and rerun or reanalyse every affected cell with the same corrected code. Mark the result as corrected after freeze.
