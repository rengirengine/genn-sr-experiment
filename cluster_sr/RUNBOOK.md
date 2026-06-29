# RUNBOOK for the SR experiment

This is the operator doc. Keep it boring. Run the gates in order. Do not interpret the matrix until the freeze and completeness checks are clean.

The experiment has three stages.

1. Stage 0 checks the fixed ORN connectivity.
2. Stage 1 checks the operating point with a small pioneer run.
3. Stage 2 runs the headline matrix.

Commands marked `[Mac]` run on the laptop. Commands marked `[cluster]` run after SSH on HPC3.

Cluster analysis runs inside `beegenn_sleep.sif`. The login Python does not have the right scientific stack. Use Apptainer for `audit_config.py`, `analyze.py`, and `validation.py` on the cluster.

## Files you actually touch

| File | Job |
|---|---|
| `gen_experiment.py` | generate `data_*`, `sim_list.txt`, and `sim_index.csv` |
| `audit_config.py` | catch stale configs, broken order pairs, odor swaps, and wrong noise patches |
| `manifest.py` | prove the config directory is the one that produced the outputs |
| `simulation_patched.py` | bind-mounted run hygiene for fixed connectivity and seeded layout |
| `run_array.pbs` | PBS array, one sub-job per simulation |
| `run_sim.pbs` | one-off resubmit for a single simulation |
| `check_fixed_connectivity.py` | Stage 0 acceptance gate |
| `analyze.py` | per-condition metrics, plots, completeness gate, SR test, benefit test |
| `validation.py` | synthetic controls and real-output controls |
| `FREEZE_CHECKLIST.md` | final-run endpoint lock |

## Non-negotiable model hygiene

`simulation_patched.py` freezes ORN to PN and ORN to LN wiring. Without this, the GeNN recompile-per-run loop redraws sparse connectivity and the thesis question is confounded.

`simulation_patched.py` also seeds the glomerular layout. Without this, jobs can use different layouts and `_ab` plus `_ba` pooling is not valid.

These fixes keep the intended BeeGenn model dynamics. They remove nuisance randomness that is not the ORN membrane noise under test.

## One-time cluster setup

HPC3 uses `shortGPUQ` and `commonGPUQ` for this workflow. The PBS files request V100 GPUs because the image CUDA build targets that generation.

Set the runtime once per shell.

```bash
[cluster] cd ~/genn-sr/cluster_sr
[cluster] RT=$(command -v apptainer)
[cluster] echo "runtime: $RT"
```

Pull the image once if needed.

```bash
[cluster] export APPTAINER_TMPDIR=$PWD/.aptmp APPTAINER_CACHEDIR=$PWD/.apcache
[cluster] mkdir -p "$APPTAINER_TMPDIR" "$APPTAINER_CACHEDIR"
[cluster] "$RT" pull beegenn_sleep.sif docker://giacthephantom/beegenn:sleep
[cluster] "$RT" inspect beegenn_sleep.sif
```

Do not load an Apptainer module unless the system actually requires it. On HPC3 it is normally a system binary. CUDA is loaded inside the PBS job on the compute node.

## Local preflight

Run this before uploading regenerated configs or changed analysis docs.

```bash
[Mac] cd /Users/purr/genn-network-model
[Mac] cd cluster_sr
[Mac] ./run_local_checks.sh ../data_accept ../data_sr ../data_sr_ss
```

This is GeNN-free. It checks Python syntax, generator determinism, config integrity, pooling, the independent paired-readout check, and synthetic validation. It does not replace Stage 0.

## Stage 0 fixed-connectivity acceptance gate

Run this before any science run. It submits two simulations and three runs per order. The gate passes only if wiring is identical across runs, every run fires, and PN spike trains still differ across runs.

Generate and upload.

```bash
[Mac] cd /Users/purr/genn-network-model
[Mac] sandbox/.venv/bin/python cluster_sr/gen_experiment.py --out data_accept \
        --n-pairs 1 --rhos 0.0 --concentrations 8e-6 --noises 1.4 --n-runs 3
[Mac] sandbox/.venv/bin/python cluster_sr/audit_config.py data_accept --expected-runs 3 --config primary
[Mac] ssh <user>@hpc3-login.unitn.it 'mkdir -p ~/genn-sr'
[Mac] scp -r data_accept cluster_sr <user>@hpc3-login.unitn.it:~/genn-sr/
```

Run.

```bash
[cluster] cd ~/genn-sr/cluster_sr
[cluster] rm -rf *_CODE outputs sr_*.[oe]*
[cluster] qsub -J 0-1 -q shortGPUQ \
            -v DATADIR=$HOME/genn-sr/data_accept,SIMLIST=$HOME/genn-sr/data_accept/sim_list.txt,SIF=$PWD/beegenn_sleep.sif \
            run_array.pbs
[cluster] qstat -tu $USER
```

Check.

```bash
[cluster] cd ~/genn-sr/cluster_sr
[cluster] RT=$(command -v apptainer)
[cluster] "$RT" exec beegenn_sleep.sif python3 check_fixed_connectivity.py --outputs outputs
[cluster] grep -iE 'error|fatal|traceback|killed|cuda|out of memory' sr_array.e* 2>/dev/null || true
```

Expected final line.

```text
ACCEPTANCE: PASS
```

If it fails, stop. Do not run the pioneer.

## Stage 1 pioneer gate

This run is cheap enough to find obvious mistakes. It uses two odor pairs, two rho levels, three concentrations, three noise levels, and both orders. It should show hard inputs off ceiling, concentration dependence, no same-odor signal, and no analysis failure.

Generate and upload.

```bash
[Mac] cd /Users/purr/genn-network-model
[Mac] sandbox/.venv/bin/python cluster_sr/gen_experiment.py --out data_pioneer \
        --n-pairs 2 --rhos 0.99 0.0 --concentrations 1e-6 8e-6 2e-5 \
        --noises 0 1.4 4.0 --n-runs 15
[Mac] sandbox/.venv/bin/python cluster_sr/audit_config.py data_pioneer --expected-runs 15 --config primary
[Mac] scp -r data_pioneer cluster_sr <user>@hpc3-login.unitn.it:~/genn-sr/
```

Run.

```bash
[cluster] cd ~/genn-sr/cluster_sr
[cluster] rm -rf *_CODE outputs sr_*.[oe]*
[cluster] N=$(wc -l < ../data_pioneer/sim_list.txt)
[cluster] qsub -J 0-$((N-1)) -q shortGPUQ \
            -v DATADIR=$HOME/genn-sr/data_pioneer,SIMLIST=$HOME/genn-sr/data_pioneer/sim_list.txt,SIF=$PWD/beegenn_sleep.sif \
            run_array.pbs
[cluster] qstat -tu $USER
```

Check completion after the queue is empty.

```bash
[cluster] cd ~/genn-sr/cluster_sr
[cluster] find outputs -maxdepth 1 -type d -name 'sr_*' | wc -l
[cluster] while IFS= read -r sim; do n=$(find "outputs/$sim/runs" -maxdepth 1 -name 'tracked_vars_*.h5' 2>/dev/null | wc -l | tr -d ' '); [ "$n" -eq 15 ] || echo "SHORT $n/15 $sim"; done < ../data_pioneer/sim_list.txt
[cluster] grep -iE 'error|fatal|traceback|killed|cuda|out of memory' sr_array.e* 2>/dev/null || true
```

Analyze and validate.

```bash
[cluster] cd ~/genn-sr/cluster_sr
[cluster] RT=$(command -v apptainer)
[cluster] "$RT" exec beegenn_sleep.sif python3 analyze.py \
            --outputs outputs --index ../data_pioneer/sim_index.csv --out pioneer
[cluster] "$RT" exec beegenn_sleep.sif python3 validation.py data \
            --outputs outputs --index ../data_pioneer/sim_index.csv
```

Bring back `pioneer.csv`, `pioneer_completeness.csv`, `pioneer_sr_test.csv`, `pioneer_benefit_pooled.csv`, validation stdout, and any error lines. The pioneer is a gate, not a thesis result.

## Stage 2 headline matrix

The canonical matrix uses 1280 simulations.

- 10 odor pairs
- rho values 0, 0.7, 0.9, 0.99
- concentrations 1e-6 and 8e-6
- ORN noise values 0, 0.5, 1.0, 1.4, 2.0, 3.0, 4.0, 6.0
- two orders
- 20 runs per order

Generate, audit, and freeze locally.

```bash
[Mac] cd /Users/purr/genn-network-model
[Mac] sandbox/.venv/bin/python cluster_sr/gen_experiment.py --out data_sr \
        --n-pairs 10 --rhos 0.0 0.7 0.9 0.99 --concentrations 1e-6 8e-6 \
        --noises 0 0.5 1.0 1.4 2.0 3.0 4.0 6.0 --n-runs 20
[Mac] sandbox/.venv/bin/python cluster_sr/audit_config.py data_sr --expected-runs 20 --config primary
[Mac] sandbox/.venv/bin/python cluster_sr/manifest.py data_sr --out data_sr.manifest
[Mac] cd cluster_sr
[Mac] ./run_local_checks.sh ../data_sr
[Mac] find . -maxdepth 1 -type f \( -name '*.py' -o -name '*.pbs' -o -name '*.sh' -o -name '*.md' \) -print0 | LC_ALL=C sort -z | xargs -0 shasum -a 256 > ../cluster_sr_analysis.sha256
```

Replace the remote config. Do not merge into an existing `data_sr`.

```bash
[Mac] cd /Users/purr/genn-network-model
[Mac] ssh <user>@hpc3-login.unitn.it 'cd ~/genn-sr && rm -rf data_sr'
[Mac] scp -r data_sr data_sr.manifest cluster_sr_analysis.sha256 <user>@hpc3-login.unitn.it:~/genn-sr/
[Mac] scp -r cluster_sr <user>@hpc3-login.unitn.it:~/genn-sr/
```

Verify on the cluster before submit.

```bash
[cluster] cd ~/genn-sr/cluster_sr
[cluster] RT=$(command -v apptainer)
[cluster] "$RT" exec beegenn_sleep.sif python3 manifest.py ../data_sr --compare ../data_sr.manifest
[cluster] "$RT" exec beegenn_sleep.sif python3 audit_config.py ../data_sr --expected-runs 20 --config primary
[cluster] find . -maxdepth 1 -type f \( -name '*.py' -o -name '*.pbs' -o -name '*.sh' -o -name '*.md' \) -print0 | LC_ALL=C sort -z | xargs -0 shasum -a 256 > ../cluster_sr_analysis.cluster.sha256
[cluster] diff -u ../cluster_sr_analysis.sha256 ../cluster_sr_analysis.cluster.sha256
```

Expected output is a matching manifest, a passing config audit, and an empty diff.

Submit only after those checks pass.

```bash
[cluster] cd ~/genn-sr/cluster_sr
[cluster] rm -rf *_CODE outputs sr_*.[oe]*
[cluster] N=$(wc -l < ../data_sr/sim_list.txt)
[cluster] echo "N=$N"
[cluster] H=$((N/2))
[cluster] qsub -J 0-$((H-1)) -q shortGPUQ \
            -v DATADIR=$HOME/genn-sr/data_sr,SIMLIST=$HOME/genn-sr/data_sr/sim_list.txt,SIF=$PWD/beegenn_sleep.sif \
            run_array.pbs
[cluster] qsub -J $H-$((N-1)) -q commonGPUQ \
            -v DATADIR=$HOME/genn-sr/data_sr,SIMLIST=$HOME/genn-sr/data_sr/sim_list.txt,SIF=$PWD/beegenn_sleep.sif \
            run_array.pbs
[cluster] qstat -tu $USER
```

Do not clean `outputs` or `_CODE` while jobs are running.

## Monitor and repair

Watch the queue.

```bash
[cluster] qstat -tu $USER
[cluster] grep -iE 'error|fatal|traceback|killed|walltime|cuda|out of memory' sr_array.e* 2>/dev/null || true
```

If progress appears to stop at a round boundary such as 640/1280, run the
progress diagnostic. It checks the expected list against `outputs/`, reports the
first missing/short simulation, scans PBS logs, and writes `resubmit_list.txt`.

```bash
[cluster] cd ~/genn-sr/cluster_sr
[cluster] RT=$(command -v apptainer)
[cluster] "$RT" exec beegenn_sleep.sif python3 check_progress.py \
            --sim-list ../data_sr/sim_list.txt --outputs outputs --expected-runs 20
```

When the queue is empty, check strict completeness.

```bash
[cluster] cd ~/genn-sr/cluster_sr
[cluster] printf '\n### output dirs, want 1280\n'
[cluster] find outputs -maxdepth 1 -type d -name 'sr_*' | wc -l
[cluster] printf '\n### incomplete sims, should print nothing\n'
[cluster] > resubmit_list.txt
[cluster] while IFS= read -r sim; do n=$(find "outputs/$sim/runs" -maxdepth 1 -name 'tracked_vars_*.h5' 2>/dev/null | wc -l | tr -d ' '); if [ "$n" -ne 20 ]; then echo "SHORT $n/20 $sim"; echo "$sim" >> resubmit_list.txt; fi; done < ../data_sr/sim_list.txt
[cluster] K=$(wc -l < resubmit_list.txt | tr -d ' ')
[cluster] echo "incomplete=$K"
[cluster] grep -iE 'error|fatal|traceback|killed|walltime|cuda|out of memory' sr_array.e* 2>/dev/null || true
```

If anything is short, resubmit only those simulations.

```bash
[cluster] cd ~/genn-sr/cluster_sr
[cluster] K=$(wc -l < resubmit_list.txt | tr -d ' ')
[cluster] while IFS= read -r sim; do rm -rf "outputs/$sim" "${sim}_CODE"; done < resubmit_list.txt
[cluster] if [ "$K" -eq 1 ]; then sim=$(cat resubmit_list.txt); qsub -N "$sim" -q shortGPUQ -v DATADIR=$HOME/genn-sr/data_sr,SIM="$sim",SIF=$PWD/beegenn_sleep.sif run_sim.pbs; fi
[cluster] if [ "$K" -gt 1 ]; then qsub -J 0-$((K-1)) -q shortGPUQ -v DATADIR=$HOME/genn-sr/data_sr,SIMLIST=$PWD/resubmit_list.txt,SIF=$PWD/beegenn_sleep.sif run_array.pbs; fi
```

Repeat the completeness check until `incomplete=0`.

## Final analysis

Run the final analysis with the strict full gate and the frozen primary cell.

```bash
[cluster] cd ~/genn-sr/cluster_sr
[cluster] RT=$(command -v apptainer)
[cluster] "$RT" exec beegenn_sleep.sif python3 analyze.py \
            --outputs outputs \
            --index ../data_sr/sim_index.csv \
            --out matrix \
            --require full \
            --expected-runs 20 \
            --primary-rho 0.99 \
            --primary-conc 1e-6 | tee matrix_analysis_stdout.txt
[cluster] "$RT" exec beegenn_sleep.sif python3 validation.py data \
            --outputs outputs \
            --index ../data_sr/sim_index.csv | tee matrix_validation_stdout.txt
```

Bring back the primary outputs.

```bash
[cluster] cat matrix_sr_test.csv
[cluster] cat matrix_benefit_pooled.csv
[cluster] awk -F, 'NR==1 || $11!="True" {print}' matrix_completeness.csv
[cluster] grep -A80 'Primary stochastic-resonance test' matrix_analysis_stdout.txt
[cluster] tail -n 80 matrix_validation_stdout.txt
[cluster] grep -iE 'error|fatal|traceback|killed|walltime|cuda|out of memory' sr_array.e* 2>/dev/null || true
```

The confirmatory row is `rho=0.99` and `concentration=1e-6` in `matrix_sr_test.csv`. Use its raw p-value. Use FDR q-values for the other SR rows. Treat `matrix_benefit_pooled.csv` as a secondary directional noise-benefit result. A monotone improvement is not stochastic resonance.

## Usual failure modes

- A manifest difference means the remote config is stale or merged. Delete remote `data_sr` and upload again.
- Bare cluster `python3` missing NumPy is normal. Use `apptainer exec`.
- Missing HDF5 files usually mean a walltime or build failure. Resubmit only short simulations.
- A single finished order is not usable. The paired design needs `_ab` and `_ba`.
- If V100 jobs never start in a queue, check queue hardware before changing the PBS file.
