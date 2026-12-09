# Stochastic resonance and odor discrimination

This repository contains the code and main results of my bachelor's thesis, *Noise-Dependent Odor Discrimination in a Threshold Communication Channel: Stochastic Facilitation in the SNN Model of the Honeybee Antennal Lobe*. In the thesis, I tested the hypothesis that membrane noise in the olfactory receptor neurons (ORNs) can improve how well a spiking model of the honeybee antennal lobe separates two similar odors. Such a noise-induced improvement is known as stochastic resonance.

I ran the simulations with [BeeGenn](https://github.com/giacThePhantom/genn-network-model), Fantoni's antennal lobe model for the GPU simulator GeNN, unmodified and inside its published container image. BeeGenn is not part of this repository.

## Experiment design

I presented the model with pairs of odors at different levels of ORN noise. The similarity of the two odors in a pair was set through a target correlation between their binding vectors. The strength of the input varied with the odor concentration. Discrimination was measured on the responses of the projection neuron (PN) population as the paired area under the receiver operating characteristic curve (AUC) of a matched-filter decoder. After running all conditions in both orders of presentation, I pooled the two orders by odor identity.

The main experiment, which I call the headline matrix, combined 10 odor pairs, four correlations (0, 0.7, 0.9 and 0.99), two concentrations (1e-6 and 8e-6) and eight noise levels from 0 to 6. The resulting 640 conditions comprised 40 trials each.

The criterion for stochastic resonance was an inverted U, in which discrimination rises at intermediate levels of noise and falls again at high levels. I tested for this shape by comparing the intermediate noise levels with both ends of the noise range in a permutation test.

I applied two corrections at runtime in `cluster_sr/simulation_patched.py` without altering the model equations. First, I held the connections from ORNs to PNs and to local neurons (LNs) constant. Under the stock sparse initialization, these connections are redrawn whenever the model is recompiled between runs. Second, I seeded the glomerular layout to keep the network identical across separately submitted jobs. The patched file is not distributed with this repository because it is derived from BeeGenn.

## Results

I treated the eight combinations of correlation and concentration as separate cells in the statistical tests. The confirmatory test, which I specified before the analysis, concerned the cell with a correlation of 0.99 and a concentration of 1e-6. In this cell, the permutation test for an inverted U resulted in a p-value of 0.777. Thus, I did not find stochastic resonance in the confirmatory cell. The remaining seven cells were exploratory. After correction for the false discovery rate, the test for an inverted U was not significant in any of them. The smallest q-value among them was 0.758.

To validate the analysis, I applied it to synthetic threshold units in which stochastic resonance is present by construction. The effect was recovered on these data, as shown in `sr_synthetic_validation.png`. The complete tables and figures of the headline matrix are in `headline_results/`.

## Reproducing

The simulations require BeeGenn in its container image (`docker://giacthephantom/beegenn:sleep`) and a PBS cluster with NVIDIA V100 GPUs. Once the BeeGenn base data are available, generate the configuration of the headline matrix with the following command.

```bash
python cluster_sr/gen_experiment.py --base <BeeGenn_base_data_dir> --out data_sr \
  --n-pairs 10 --rhos 0.0 0.7 0.9 0.99 --concentrations 1e-6 8e-6 \
  --noises 0 0.5 1.0 1.4 2.0 3.0 4.0 6.0 --n-runs 20
```

The remaining steps, documented in `cluster_sr/RUNBOOK.md`, follow a fixed order. Complete the acceptance check of the connectivity correction and then a small pilot run before submitting the headline matrix. The checks that do not require GeNN can be run locally with `cluster_sr/run_local_checks.sh`.

## Provenance

I recorded the SHA-256 hashes of all generated configuration files in `data_sr.manifest` to prevent cached outputs from being mixed with different inputs. The hashes of the analysis code at the time of the final run are stored in `cluster_sr_analysis.sha256`. To compare the current files with these hashes, run the following command from the repository root.

```bash
cd cluster_sr && sha256sum -c ../cluster_sr_analysis.sha256
```

All code files in the repository match their recorded hashes. The file `simulation_patched.py` appears as missing, since the repository does not include it. Because I edited the text of `RUNBOOK.md` and `FREEZE_CHECKLIST.md` after the run, their hashes differ from the recorded ones.

## Contents

```
cluster_sr/                   experiment generator, PBS scripts, analysis and validation (see its README)
sandbox_sr/                   standalone prototypes of the synthetic validation and the pipeline checks
headline_results/             results and logs of the headline matrix
data_sr.manifest              hashes of the generated configurations
cluster_sr_analysis.sha256    hashes of the analysis code at the final run
sr_synthetic_validation.png   the analysis applied to synthetic data
```
