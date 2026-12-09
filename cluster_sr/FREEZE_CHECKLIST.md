# Final-run freeze checklist

Complete this checklist before running the headline matrix and again before the final analysis. Choose the endpoint and freeze all input and analysis files before any result is visible. Once the run is complete, accept the result as it stands.

We do not modify Fantoni's BeeGenn model at any step.

## 1. Declare the confirmatory endpoint

Enter the values before examining the headline output.

| Field | Value |
| --- | --- |
| Data configuration directory | |
| Output directory | |
| Primary metric | `paired AUC` from `discriminate_paired` |
| Primary significance test | Inverted-U test in `sr_shape_test` |
| Primary rho | |
| Primary concentration | |
| Noise grid | |
| Number of odor pairs | |
| Runs per order | |
| Completeness rule | `--require full --expected-runs 20` for the headline matrix |
| Exclusion rule | Cells that are incomplete or not counterbalanced are dropped before the HDF5 files are read. |

We treat as exploratory any analysis not recorded here in advance. The planned confirmatory cell of the canonical headline matrix has a rho of 0.99 and a concentration of 1e-6.

## 2. Freeze the generated configuration files

Run these commands from the repository root with the local Python interpreter that has NumPy installed. From any other directory, adjust the paths.

```bash
sandbox/.venv/bin/python cluster_sr/manifest.py data_sr --out data_sr.manifest
sandbox/.venv/bin/python cluster_sr/audit_config.py data_sr --expected-runs 20 --config primary
```

Store `data_sr.manifest` with the results. Compare any regenerated `data_sr` against the stored manifest before reusing outputs.

```bash
sandbox/.venv/bin/python cluster_sr/manifest.py data_sr --compare data_sr.manifest
```

Treat the configuration as identical byte for byte only if all files match the stored manifest. Do not combine outputs generated from mismatched configurations unless the difference is understood and documented.

## 3. Freeze the analysis files

Before uploading, hash the analysis files from within `cluster_sr/`.

```bash
find . -maxdepth 1 -type f \( -name '*.py' -o -name '*.pbs' -o -name '*.sh' -o -name '*.md' \) \
  -print0 | LC_ALL=C sort -z | xargs -0 shasum -a 256 > ../cluster_sr_analysis.sha256
```

We set `LC_ALL=C` to obtain the same file-name order on macOS and Linux.

Repeat the hashing on the cluster after the upload, with a separate output file.

```bash
find . -maxdepth 1 -type f \( -name '*.py' -o -name '*.pbs' -o -name '*.sh' -o -name '*.md' \) \
  -print0 | LC_ALL=C sort -z | xargs -0 shasum -a 256 > ../cluster_sr_analysis.cluster.sha256

diff -u ../cluster_sr_analysis.sha256 ../cluster_sr_analysis.cluster.sha256
```

The diff should be empty. Normalize the sort order of older hash files before comparing them.

```bash
diff <(LC_ALL=C sort a.sha256) <(LC_ALL=C sort b.sha256)
```

## 4. Run the local gates

Run these gates on the local machine before the upload.

```bash
cd cluster_sr
./run_local_checks.sh ../data_sr
```

`run_local_checks.sh` checks the syntax and the determinism of the generator, audits the configuration files, tests HDF5 pooling on synthetic data, runs the independent paired-readout check and performs the synthetic validation.

Passing these gates does not establish that the GeNN model behaves as intended. We verify the behavior of the model in Stage 0, the acceptance gate on the cluster.

## 5. Run the cluster gates

On the cluster, run the commands inside the Apptainer image, because the Python interpreter on the login node may lack NumPy and PyTables.

```bash
cd ~/genn-sr/cluster_sr
RT=$(command -v apptainer)
"$RT" exec beegenn_sleep.sif python3 manifest.py ../data_sr --compare ../data_sr.manifest
"$RT" exec beegenn_sleep.sif python3 audit_config.py ../data_sr --expected-runs 20 --config primary
```

Do not trust the headline outputs until you have confirmed the conditions below.

- Stage 0 printed a passing acceptance line.
- All simulations produced the expected number of `tracked_vars_*.h5` files.
- Outputs for both odor orders, `_ab` and `_ba`, exist for all conditions.
- The ORN-to-PN and ORN-to-LN fingerprints remain stable across runs in the acceptance gate.
- PN spike trains differ between runs despite the stable fingerprints.
- Same-odor controls remain near chance level.

## 6. Interpret the result without changing the endpoint

Report a nonsignificant result for the primary endpoint as the confirmatory finding. Do not switch the endpoint to a different cell or noise range after seeing the matrix.

If a genuine bug is discovered after the freeze, fix it once and record the fix in `../sr_decisions_log.md`. Then rerun or reanalyze all affected cells with the same corrected code. Label the result as corrected after the freeze.# Final-run freeze checklist

Use this before the headline matrix and again before final analysis. Pick the endpoint before seeing the result, freeze the inputs, freeze the analysis files, then live with the answer.

This checklist does not change Fantoni's BeeGenn model. 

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
