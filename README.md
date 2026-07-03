 # Stochastic Resonance & Odor Discrimination

  This repository contains the stochastic resonance experiment code, analysis scripts,
  validation scripts, figures, and headline result tables for my thesis "Noise-Dependent Odor
  Discrimination in a Threshold Communication Channel: Stochastic Facilitation in the SNN Model of the Honeybee Antennal Lobe"

  Files/dirs are (with separate readme)
  - `cluster_sr/` SR experiment generation, audit, manifest, analysis, validation,
    and cluster helper scripts. 
  - `sandbox_sr/` standalone SR validation/prototype scripts.
  - `headline_results/` headline matrix result tables and plots.
  - `data_sr.manifest` and `cluster_sr_analysis.sha256` frozen-run provenance files.

 Obtain [BeeGenn](https://github.com/giacThePhantom/genn-network-model) and the base model files,
 then use the SR scripts here to generate and audit experiment configs.

  ## Reproducing

  Example:

  ```bash
  python cluster_sr/gen_experiment.py --base <BeeGenn_base_data_dir> --out data_sr \
    --n-pairs 10 --rhos 0.0 0.7 0.9 0.99 --concentrations 1e-6 8e-6 \
    --noises 0 0.5 1.0 1.4 2.0 3.0 4.0 6.0 --n-runs 20
