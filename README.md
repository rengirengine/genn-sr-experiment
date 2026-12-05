# Stochastic resonance and odor discrimination

Experiment code, analysis scripts and headline results of my bachelor's thesis, *Noise-Dependent Odor Discrimination in a Threshold Communication Channel: Stochastic Facilitation in the SNN Model of the Honeybee Antennal Lobe*. The question is whether membrane noise in the olfactory receptor neurons (ORNs) can improve how well a spiking model of the honeybee antennal lobe separates two similar odors, the effect known as stochastic resonance.

The simulations use [BeeGenn](https://github.com/giacThePhantom/genn-network-model), Fantoni's antennal lobe model for GeNN, unchanged and inside its published container image. This repository contains only what was added around it: the generator for the experiment configurations, a runtime patch, the analysis and the validation.

## Experiment design

Each condition presents a pair of odors whose binding vectors have a target correlation ρ, at a given concentration and ORN noise level. ρ sets how similar the two odors are and the concentration sets the input strength. The readout is the projection neuron (PN) population, and the measure of discrimination is a paired AUC from a matched-filter decoder. Every condition runs in both presentation orders, and the analysis pools the two orders by odor identity.

The headline matrix has 10 odor pairs, four correlations (0, 0.7, 0.9 and 0.99), two concentrations (1e-6 and 8e-6) and eight noise levels from 0 to 6, which gives 640 conditions with 40 trials each. Stochastic resonance counts only as an inverted U: discrimination has to rise at intermediate noise and fall again at high noise, tested with a permutation test against both ends.

`cluster_sr/simulation_patched.py` makes two corrections at runtime without changing the model equations. It fixes the ORN-to-PN and ORN-to-LN connectivity, which the stock sparse initialisation would otherwise redraw whenever GeNN recompiles the model between runs, and it seeds the glomerular layout so that separately submitted jobs use the same network. The file is derived from BeeGenn and is therefore not included here.

## Results

The confirmatory test was fixed before the analysis at ρ = 0.99 and concentration 1e-6. There the inverted-U test gives p = 0.777, so the experiment shows no stochastic resonance in that condition. The other seven cells are exploratory; none of them passes the false discovery rate correction (the smallest q-value is 0.758). The complete tables and figures are in `headline_results/`, and `sr_synthetic_validation.png` shows the analysis recovering the effect on synthetic threshold units, where it is present by construction.

## Reproducing

The simulations need BeeGenn, its container image (`docker://giacthephantom/beegenn:sleep`) and a PBS cluster with NVIDIA V100 GPUs. With the BeeGenn base data in place, the configuration of the headline matrix is generated with

```bash
python cluster_sr/gen_experiment.py --base <BeeGenn_base_data_dir> --out data_sr \
  --n-pairs 10 --rhos 0.0 0.7 0.9 0.99 --concentrations 1e-6 8e-6 \
  --noises 0 0.5 1.0 1.4 2.0 3.0 4.0 6.0 --n-runs 20
```

`cluster_sr/RUNBOOK.md` describes the remaining steps, whose order is fixed: the acceptance check of the fixed connectivity, a small pilot run, and only then the headline matrix. `cluster_sr/run_local_checks.sh` runs the checks that do not need GeNN.

## Provenance

`data_sr.manifest` lists the SHA-256 of every generated configuration file, so that cached outputs cannot be mixed with different inputs. `cluster_sr_analysis.sha256` records the hashes of the analysis code at the time of the final run:

```bash
cd cluster_sr && sha256sum -c ../cluster_sr_analysis.sha256
```

All code files match. `simulation_patched.py` is reported as missing, because it is not distributed, and `RUNBOOK.md` and `FREEZE_CHECKLIST.md` differ because their text was edited after the run.

## Contents

```
cluster_sr/                   experiment generator, PBS scripts, analysis, validation (see its README)
sandbox_sr/                   standalone prototypes: synthetic SR validation and pipeline checks
headline_results/             tables, figures and log output of the headline matrix
data_sr.manifest              hashes of the generated configurations
cluster_sr_analysis.sha256    hashes of the analysis code at the final run
sr_synthetic_validation.png   the analysis on synthetic data
```
