# Stochastic resonance odor discrimination experiment

This folder contains the runnable experiment for the thesis **Stochastic Resonance and Odor Discrimination in a Model Honeybee Antennal Lobe**.

Fantoni's BeeGenn model of the honeybee antennal lobe is run inside the published BeeGenn sleep container image. The model package is not modified. The odors, noise levels, concentrations and run list are specified in generated configuration files. At runtime, `simulation_patched.py` is bind-mounted into the container as the BeeGenn entry point. Its two corrections to the stock run mechanics are described under [Runtime corrections](#runtime-corrections).

Submit jobs in the order given in [`RUNBOOK.md`](RUNBOOK.md). Run the acceptance gate first and the pioneer gate second. Do not submit the headline matrix until the fixed-connectivity check, the configuration audit and the pioneer data controls have passed.

The calibration history and methodological decisions are recorded in [`../sr_decisions_log.md`](../sr_decisions_log.md).

## Experimental design

The swept parameter is olfactory receptor neuron (ORN) membrane noise, stored as `orn_noise`. Olfactory receptor (OR) temperature noise is disabled. Projection neuron (PN) and local interneuron (LN) membrane noise remain at the tuned baseline value of 1.4 in the primary configuration. Both are set to zero in the secondary configuration, which is selected with `--sole-source`. In this configuration, ORN membrane noise is the sole source of noise.

Each protocol contains two explicitly defined odor binding vectors, constructed to have a target correlation rho. The angular difficulty of the task is set by rho, whereas stimulus intensity is set by concentration. Input discriminability is determined by both parameters together. The similarity argument and the collapse figure are presented in [`../sr_similarity.md`](../sr_similarity.md).

All conditions are run in both presentation orders. In runs with the suffix `_ab`, odor A is presented first. The suffix `_ba` is used for the reverse order. For the analysis, responses are pooled by odor identity across the two orders. Odor pairs are treated as random-effect replicates.

Odor identity is decoded from the activity of the PN population. The performance measure is the paired area under the receiver operating characteristic curve (AUC) from the matched design.

The primary stochastic resonance (SR) claim requires an inverted-U relation between noise and discrimination, in which performance rises at intermediate noise levels and falls again at high noise levels.

## Runtime corrections

The connections from ORNs to PNs and LNs are defined explicitly in `simulation_patched.py` and held fixed. With the stock procedural sparse draw, the connections can be redrawn when the model is recompiled before each run. The resulting connectivity noise would be larger than the ORN noise under test.

The glomerular layout is also drawn from a fixed seed. Without the seed, different layouts could be drawn in separate jobs. Pooling across presentation orders would be invalid in that case, because the pooled responses would originate in different networks.

The corrections were designed to remove nuisance variation between runs and between jobs without changing the model equations.

## File map

| File | Contents |
|---|---|
| `constants.py` | Shared architecture and calibration constants |
| `naming.py` | Condition names and helpers for the `_ab` and `_ba` suffixes |
| `odor_math.py` | Odor vectors and similarity metrics |
| `gen_experiment.py` | Generation of a `data_*` configuration directory |
| `audit_config.py` | Checks on generated configurations before upload or submission |
| `manifest.py` | Hashes of generated configurations, used to prevent cached outputs from being mixed with new inputs |
| `simulation_patched.py` | Bind-mounted BeeGenn entry point with fixed connectivity and a seeded glomerular layout |
| `run_array.pbs` | PBS array runner with one sub-job per simulation |
| `run_sim.pbs` | Runner for resubmitting a single simulation |
| `discrimination.py` | Matched-filter decoder, AUC, error rate and permutation tests |
| `dataset.py` | HDF5 file reading and order-balance audit |
| `analyze.py` | Analysis of the headline matrix, plots, completeness gate, SR test and benefit test |Stochastic resonance odor discrimination experiment

This folder contains the runnable experiment for the thesis Stochastic Resonance and Odor Discrimination in a Model Honeybee Antennal Lobe.

Fantoni's BeeGenn model of the honeybee antennal lobe is run inside the published BeeGenn sleep container image. The model package is not modified. The odors, noise levels, concentrations and run list are specified in generated configuration files. At runtime, simulation_patched.py is bind-mounted into the container as the BeeGenn entry point. Its two corrections to the stock run mechanics are described under Runtime corrections.

Submit jobs in the order given in RUNBOOK.md. Run the acceptance gate first and the pioneer gate second. Do not submit the headline matrix until the fixed-connectivity check, the configuration audit and the pioneer data controls have passed.

The calibration history and methodological decisions are recorded in ../sr_decisions_log.md.

Experimental design

The swept parameter is olfactory receptor neuron (ORN) membrane noise, stored as orn_noise. Olfactory receptor (OR) temperature noise is disabled. Projection neuron (PN) and local interneuron (LN) membrane noise remain at the tuned baseline value of 1.4 in the primary configuration. Both are set to zero in the secondary configuration, which is selected with --sole-source. In this configuration, ORN membrane noise is the sole source of noise.

Each protocol contains two explicitly defined odor binding vectors, constructed to have a target correlation rho. The angular difficulty of the task is set by rho, whereas stimulus intensity is set by concentration. Input discriminability is determined by both parameters together. The similarity argument and the collapse figure are presented in ../sr_similarity.md.

All conditions are run in both presentation orders. In runs with the suffix _ab, odor A is presented first. The suffix _ba is used for the reverse order. For the analysis, responses are pooled by odor identity across the two orders. Odor pairs are treated as random-effect replicates.

Odor identity is decoded from the activity of the PN population. The performance measure is the paired area under the receiver operating characteristic curve (AUC) from the matched design.

The primary stochastic resonance (SR) claim requires an inverted-U relation between noise and discrimination, in which performance rises at intermediate noise levels and falls again at high noise levels.

Runtime corrections

The connections from ORNs to PNs and LNs are defined explicitly in simulation_patched.py and held fixed. With the stock procedural sparse draw, the connections can be redrawn when the model is recompiled before each run. The resulting connectivity noise would be larger than the ORN noise under test.

The glomerular layout is also drawn from a fixed seed. Without the seed, different layouts could be drawn in separate jobs. Pooling across presentation orders would be invalid in that case, because the pooled responses would originate in different networks.

The corrections were designed to remove nuisance variation between runs and between jobs without changing the model equations.

File map
File	Contents
constants.py	Shared architecture and calibration constants
naming.py	Condition names and helpers for the _ab and _ba suffixes
odor_math.py	Odor vectors and similarity metrics
gen_experiment.py	Generation of a data_* configuration directory
audit_config.py	Checks on generated configurations before upload or submission
manifest.py	Hashes of generated configurations, used to prevent cached outputs from being mixed with new inputs
simulation_patched.py	Bind-mounted BeeGenn entry point with fixed connectivity and a seeded glomerular layout
run_array.pbs	PBS array runner with one sub-job per simulation
run_sim.pbs	Runner for resubmitting a single simulation
discrimination.py	Matched-filter decoder, AUC, error rate and permutation tests
dataset.py	HDF5 file reading and order-balance audit
analyze.py	Analysis of the headline matrix, plots, completeness gate, SR test and benefit test# SR odor discrimination experiment

This folder is the runnable experiment for the thesis **Stochastic Resonance and Odor Discrimination in a Model Honeybee Antennal Lobe**.

The experiment uses Fantoni's BeeGenn honeybee antennal lobe model inside the published BeeGenn sleep image. The model package stays intact. Generated config files define the odors, noise levels, concentrations, and run list. `simulation_patched.py` is bind-mounted at runtime to keep the run mechanics honest.

Use [`RUNBOOK.md`](RUNBOOK.md) when running jobs. The order is fixed. Acceptance gate first. Pioneer gate second. Headline matrix last. Do not run the matrix until the fixed-connectivity check, config audit, and pioneer data controls pass.

The calibration trail and method decisions are in [`../sr_decisions_log.md`](../sr_decisions_log.md).

## Experiment contract

- The swept noise is ORN membrane noise, stored as `orn_noise`.
- OR temperature noise is off.
- PN and LN membrane noise stay at the tuned baseline of 1.4 in the primary config.
- `--sole-source` is a secondary config that also zeros PN and LN noise.
- Each protocol has two explicit odor binding vectors built to a target correlation rho.
- Rho controls angular difficulty.
- Concentration controls intensity.
- Together, rho and concentration set input discriminability.
- The readout is the PN population.
- The metric is paired AUC from the matched design.
- Every condition runs in both presentation orders.
- `_ab` means odor A first.
- `_ba` means odor B first.
- Analysis pools by odor identity, not by time slot.
- Odor pairs are random-effect replicates.
- The primary SR claim needs an inverted-U, meaning discrimination rises at intermediate noise and falls again at high noise.

For the similarity argument and collapse figure, see [`../sr_similarity.md`](../sr_similarity.md).

## The two runtime fixes that matter

`simulation_patched.py` fixes two things that otherwise break the thesis question.

First, ORN to PN and ORN to LN connectivity is explicit and frozen. The stock procedural sparse draw can change during the recompile-per-run loop. That makes connectivity noise larger than the ORN noise being tested.

Second, the glomerular layout is seeded. Without this, separate jobs can draw different layouts and order pooling becomes invalid.

These fixes do not change the intended network model equations. They remove unwanted run-to-run and job-to-job nuisance variation.

## File map

| File | Use |
|---|---|
| `constants.py` | shared architecture and calibration constants |
| `naming.py` | condition names and `_ab` or `_ba` helpers |
| `odor_math.py` | odor vectors and similarity metrics |
| `gen_experiment.py` | creates a `data_*` config directory |
| `audit_config.py` | checks generated configs before upload or submit |
| `manifest.py` | hashes generated configs so cached outputs are not mixed with new inputs |
| `simulation_patched.py` | bind-mounted BeeGenn entry point with fixed connectivity and seeded layout |
| `run_array.pbs` | PBS array runner with one sub-job per sim |
| `run_sim.pbs` | single-sim resubmit runner |
| `discrimination.py` | matched-filter decoder, AUC, error rate, and permutation tests |
| `dataset.py` | HDF5 reading and order-balance audit |
| `analyze.py` | matrix analysis, plots, completeness gate, SR test, benefit test |
| `validation.py` | synthetic controls and real-data controls |
| `independent_check.py` | independent paired-readout cross-check |
| `run_local_checks.sh` | local GeNN-free checks |
| `similarity_figure.py` | similarity grounding figure |
| `plot_style.py` | publication plot style |
| `FREEZE_CHECKLIST.md` | final-run guard against endpoint drift |

## Analysis shape

`discrimination.py` is pure decoder math. `dataset.py` owns file reading and counterbalance logic. `analyze.py` and `validation.py` are thin drivers over those layers.

The headline outputs are normally these files.

| Output | Meaning |
|---|---|
| `matrix.csv` | per-condition AUC, d prime, error rate, confidence interval, and PN similarity |
| `matrix_completeness.csv` | strict balance and run-count audit |
| `matrix_sr_test.csv` | primary inverted-U SR test by rho and concentration |
| `matrix_benefit_pooled.csv` | secondary maxT noise-benefit test |
| `matrix.png` and `matrix.pdf` | main AUC versus noise figure |
| `matrix_collapse.png` and `matrix_collapse.pdf` | benefit versus zero-noise baseline collapse |

The primary endpoint is declared before analysis. Other cells are exploratory unless the freeze file says otherwise.

## Local checks

Run the local checks before uploading regenerated configs or changed analysis docs.

```bash
cd cluster_sr
./run_local_checks.sh ../data_accept ../data_sr ../data_sr_ss
```

This catches syntax, generator determinism, config drift, pooling regressions, and decoder bugs. It does not prove the GeNN sparse-connectivity patch worked. Stage 0 in the runbook is still mandatory.
