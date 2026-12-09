# Runbook for the stochastic resonance experiment

This document specifies the operating procedure for the stochastic resonance (SR) experiment. Complete the gates in the order given. Do not interpret the matrix until the freeze and completeness checks pass.

## Stages

1. Verify in Stage 0 that the connectivity of the olfactory receptor neurons (ORNs) remains fixed across runs.
2. Check the operating point in Stage 1 with a small pioneer run.
3. Run the headline matrix in Stage 2.

Execute commands marked `[Mac]` on the laptop and commands marked `[cluster]` on HPC3 after connecting through SSH. On the cluster, run the Python scripts through Apptainer inside `beegenn_sleep.sif`. The interpreter on the login node lacks NumPy and the rest of the required scientific stack.

## Operator files

| File | Operator task |
|---|---|
| `gen_experiment.py` | Generate the `data_*` directories, `sim_list.txt` and `sim_index.csv`. |
| `audit_config.py` | Detect stale configurations, broken order pairs, swapped odors and incorrect noise patches. |
| `manifest.py` | Verify that the outputs came from this configuration directory. |
| `simulation_patched.py` | Apply the bind-mounted run-hygiene fixes described under model hygiene. |
| `run_array.pbs` | Submit a PBS array with one sub-job per simulation. |
| `run_sim.pbs` | Resubmit a single simulation. |
| `check_fixed_connectivity.py` | Run the Stage 0 acceptance gate. |
| `analyze.py` | Compute per-condition metrics and plots. Run the completeness gate and the SR and benefit tests. |
| `validation.py` | Run the controls on synthetic data and on real outputs. |
| `FREEZE_CHECKLIST.md` | Lock the endpoints of the final run. |

## Mandatory model hygiene

In `simulation_patched.py`, the connectivity from ORNs to projection neurons (PNs) and local neurons (LNs) is held constant across runs. Without this patch, GeNN recompiles the model for every run and draws new sparse connectivity in the process. Differences in wiring would confound the thesis question.

The glomerular layout is seeded in the same script. If the layout were left unseeded, separate jobs could use different layouts. Pooling the `_ab` and `_ba` orders would then be invalid.

Neither fix alters the intended BeeGenn dynamics. The fixes remove nuisance randomness other than the ORN membrane noise under test.

## One-time cluster setup

Submit this workflow to the `shortGPUQ` and `commonGPUQ` queues on HPC3. The PBS files specify V100 GPUs because the CUDA code in the image was compiled for that generation. If V100 jobs never start in a queue, check the hardware of that queue before editing the PBS files.

Apptainer is normally installed as a system binary on HPC3. Do not load an Apptainer module unless the system requires one. CUDA is loaded inside the PBS job on the compute node.

Set the container runtime once per shell session.

```bash
[cluster] cd ~/genn-sr/cluster_sr
[cluster] RT=$(command -v apptainer)
[cluster] echo "runtime: $RT"
```

Pull the image if it is not already present.

```bash
[cluster] export APPTAINER_TMPDIR=$PWD/.aptmp APPTAINER_CACHEDIR=$PWD/.apcache
[cluster] mkdir -p "$APPTAINER_TMPDIR" "$APPTAINER_CACHEDIR"
[cluster] "$RT" pull beegenn_sleep.sif docker://giacthephantom/beegenn:sleep
[cluster] "$RT" inspect beegenn_sleep.sif
```

## Local preflight

Run the local preflight before uploading regenerated configurations or modified analysis files.

```bash
[Mac] cd /Users/purr/genn-network-model
[Mac] cd cluster_sr
[Mac] ./run_local_checks.sh ../data_accept ../data_sr ../data_sr_ss
```

The preflight runs without GeNN and covers Python syntax, generator determinism, configuration integrity, pooling, the independent paired-readout check and synthetic validation. Run Stage 0 even when the preflight passes.

## Stage 0 fixed-connectivity acceptance gate

Complete this gate before any scientific run. The gate consists of two simulations, one per order, with three runs in each. For the gate to pass, the wiring must be identical across runs while the PN spike trains still differ from run to run. Every run must also produce spikes.

Generate and audit the configuration on the laptop, then upload it to the cluster.

```bash
[Mac] cd /Users/purr/genn-network-model
[Mac] sandbox/.venv/bin/python cluster_sr/gen_experiment.py --out data_accept \
        --n-pairs 1 --rhos 0.0 --concentrations 8e-6 --noises 1.4 --n-runs 3
[Mac] sandbox/.venv/bin/python cluster_sr/audit_config.py data_accept --expected-runs 3 --config primary
[Mac] ssh <user>@hpc3-login.unitn.it 'mkdir -p ~/genn-sr'
[Mac] scp -r data_accept cluster_sr <user>@hpc3-login.unitn.it:~/genn-sr/
```

Submit the array on the cluster.

```bash
[cluster] cd ~/genn-sr/cluster_sr
[cluster] rm -rf *_CODE outputs sr_*.[oe]*
[cluster] qsub -J 0-1 -q shortGPUQ \
            -v DATADIR=$HOME/genn-sr/data_accept,SIMLIST=$HOME/genn-sr/data_accept/sim_list.txt,SIF=$PWD/beegenn_sleep.sif \
            run_array.pbs
[cluster] qstat -tu $USER
```

After the jobs finish, run the acceptance check and scan the error logs.

```bash
[cluster] cd ~/genn-sr/cluster_sr
[cluster] RT=$(command -v apptainer)
[cluster] "$RT" exec beegenn_sleep.sif python3 check_fixed_connectivity.py --outputs outputs
[cluster] grep -iE 'error|fatal|traceback|killed|cuda|out of memory' sr_array.e* 2>/dev/null || true
```

The last line of the output should read `ACCEPTANCE: PASS`. Do not proceed to the pioneer run if the gate fails.

## Stage 1 pioneer gate

Use the pioneer run to detect obvious mistakes at low cost. Its configuration includes two odor pairs, two rho levels, three concentrations and three noise levels, all in both orders. In a successful pioneer, performance on hard inputs stays below ceiling and varies with concentration, while same-odor controls do not produce a signal. The analysis must also complete without errors.

Generate and audit the pioneer configuration before uploading it.

```bash
[Mac] cd /Users/purr/genn-network-model
[Mac] sandbox/.venv/bin/python cluster_sr/gen_experiment.py --out data_pioneer \
        --n-pairs 2 --rhos 0.99 0.0 --concentrations 1e-6 8e-6 2e-5 \
        --noises 0 1.4 4.0 --n-runs 15
[Mac] sandbox/.venv/bin/python cluster_sr/audit_config.py data_pioneer --expected-runs 15 --config primary
[Mac] scp -r data_pioneer cluster_sr <user>@hpc3-login.unitn.it:~/genn-sr/
```

Submit the pioneer array.

```bash
[cluster] cd ~/genn-sr/cluster_sr
[cluster] rm -rf *_CODE outputs sr_*.[oe]*
[cluster] N=$(wc -l < ../data_pioneer/sim_list.txt)
[cluster] qsub -J 0-$((N-1)) -q shortGPUQ \
            -v DATADIR=$HOME/genn-sr/data_pioneer,SIMLIST=$HOME/genn-sr/data_pioneer/sim_list.txt,SIF=$PWD/beegenn_sleep.sif \
            run_array.pbs
[cluster] qstat -tu $USER
```

Once the queue is empty, confirm that all simulations completed and scan the error logs.

```bash
[cluster] cd ~/genn-sr/cluster_sr
[cluster] find outputs -maxdepth 1 -type d -name 'sr_*' | wc -l
[cluster] while IFS= read -r sim; do n=$(find "outputs/$sim/runs" -maxdepth 1 -name 'tracked_vars_*.h5' 2>/dev/null | wc -l | tr -d ' '); [ "$n" -eq 15 ] || echo "SHORT $n/15 $sim"; done < ../data_pioneer/sim_list.txt
[cluster] grep -iE 'error|fatal|traceback|killed|cuda|out of memory' sr_array.e* 2>/dev/null || true
```

Run the analysis and the validation inside the container.

```bash
[cluster] cd ~/genn-sr/cluster_sr
[cluster] RT=$(command -v apptainer)
[cluster] "$RT" exec beegenn_sleep.sif python3 analyze.py \
            --outputs outputs --index ../data_pioneer/sim_index.csv --out pioneer
[cluster] "$RT" exec beegenn_sleep.sif python3 validation.py data \
            --outputs outputs --index ../data_pioneer/sim_index.csv
```

Retrieve `pioneer.csv`, `pioneer_completeness.csv`, `pioneer_sr_test.csv` and `pioneer_benefit_pooled.csv`, together with the standard output of the validation and any error lines. The pioneer serves as a gate. Do not report its results as thesis findings.

## Stage 2 headline matrix

The canonical matrix contains 1280 simulations.

| Factor | Levels |
|---|---|
| Odor pairs | 10 |
| rho | 0, 0.7, 0.9 and 0.99 |
| Concentration | 1e-6 and 8e-6 |
| ORN noise | 0, 0.5, 1.0, 1.4, 2.0, 3.0, 4.0 and 6.0 |
| Order | `_ab` and `_ba` |
| Runs per simulation | 20 |

Generate and audit the headline configuration locally, then record its manifest. Run the local checks and save the checksums of the analysis files before uploading.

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

Replace the remote configuration instead of merging it into an existing `data_sr` directory.

```bash
[Mac] cd /Users/purr/genn-network-model
[Mac] ssh <user>@hpc3-login.unitn.it 'cd ~/genn-sr && rm -rf data_sr'
[Mac] scp -r data_sr data_sr.manifest cluster_sr_analysis.sha256 <user>@hpc3-login.unitn.it:~/genn-sr/
[Mac] scp -r cluster_sr <user>@hpc3-login.unitn.it:~/genn-sr/
```

Verify the upload on the cluster before submitting any jobs.

```bash
[cluster] cd ~/genn-sr/cluster_sr
[cluster] RT=$(command -v apptainer)
[cluster] "$RT" exec beegenn_sleep.sif python3 manifest.py ../data_sr --compare ../data_sr.manifest
[cluster] "$RT" exec beegenn_sleep.sif python3 audit_config.py ../data_sr --expected-runs 20 --config primary
[cluster] find . -maxdepth 1 -type f \( -name '*.py' -o -name '*.pbs' -o -name '*.sh' -o -name '*.md' \) -print0 | LC_ALL=C sort -z | xargs -0 shasum -a 256 > ../cluster_sr_analysis.cluster.sha256
[cluster] diff -u ../cluster_sr_analysis.sha256 ../cluster_sr_analysis.cluster.sha256
```

Proceed only if the manifests match and the configuration audit passes. The checksum `diff` must also be empty. If the manifests differ, the remote configuration is stale or was merged with an older copy. In that case, delete the remote `data_sr` directory and upload it again.

Once these checks pass, submit the first half of the array to `shortGPUQ` and the second half to `commonGPUQ`.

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

Do not delete `outputs` or the `_CODE` directories while jobs are running.

## Monitoring and repair

Monitor the queue and the error logs while the jobs run.

```bash
[cluster] qstat -tu $USER
[cluster] grep -iE 'error|fatal|traceback|killed|walltime|cuda|out of memory' sr_array.e* 2>/dev/null || true
```

If progress appears to stop at a round boundary, such as 640 of 1280 simulations, run the progress diagnostic `check_progress.py`. Use it to compare the expected simulation list with `outputs/`, locate the first missing or short simulation, scan the PBS logs and write `resubmit_list.txt`.

```bash
[cluster] cd ~/genn-sr/cluster_sr
[cluster] RT=$(command -v apptainer)
[cluster] "$RT" exec beegenn_sleep.sif python3 check_progress.py \
            --sim-list ../data_sr/sim_list.txt --outputs outputs --expected-runs 20
```

Check strict completeness once the queue is empty.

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

Missing HDF5 files usually result from walltime overruns or build failures. Resubmit only the short simulations after deleting their partial outputs and `_CODE` directories.

```bash
[cluster] cd ~/genn-sr/cluster_sr
[cluster] K=$(wc -l < resubmit_list.txt | tr -d ' ')
[cluster] while IFS= read -r sim; do rm -rf "outputs/$sim" "${sim}_CODE"; done < resubmit_list.txt
[cluster] if [ "$K" -eq 1 ]; then sim=$(cat resubmit_list.txt); qsub -N "$sim" -q shortGPUQ -v DATADIR=$HOME/genn-sr/data_sr,SIM="$sim",SIF=$PWD/beegenn_sleep.sif run_sim.pbs; fi
[cluster] if [ "$K" -gt 1 ]; then qsub -J 0-$((K-1)) -q shortGPUQ -v DATADIR=$HOME/genn-sr/data_sr,SIMLIST=$PWD/resubmit_list.txt,SIF=$PWD/beegenn_sleep.sif run_array.pbs; fi
```

Repeat the completeness check until the output reads `incomplete=0`. Conditions with a single finished order are unusable, because the paired design requires both `_ab` and `_ba`.

## Final analysis

Run the final analysis with the full completeness requirement and the frozen primary cell.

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

Retrieve the primary outputs.

```bash
[cluster] cat matrix_sr_test.csv
[cluster] cat matrix_benefit_pooled.csv
[cluster] awk -F, 'NR==1 || $11!="True" {print}' matrix_completeness.csv
[cluster] grep -A80 'Primary stochastic-resonance test' matrix_analysis_stdout.txt
[cluster] tail -n 80 matrix_validation_stdout.txt
[cluster] grep -iE 'error|fatal|traceback|killed|walltime|cuda|out of memory' sr_array.e* 2>/dev/null || true
```

The confirmatory row in `matrix_sr_test.csv` has a rho of 0.99 and a concentration of 1e-6. Base the confirmatory inference on the raw p-value of this row. Evaluate the other SR rows with their false discovery rate (FDR) q-values. Treat `matrix_benefit_pooled.csv` as a secondary, directional result on noise benefit. Do not describe monotone improvement as stochastic resonance, which requires performance to peak at an intermediate noise level.# RUNBOOK for the SR experiment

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
