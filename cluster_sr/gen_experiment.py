#!/usr/bin/env python3
"""Generate the BeeGenn data directory and job list for the SR sweep.

From an existing data directory it builds a new one configured for the
stochastic-resonance odor-discrimination experiment. The experiment varies four
things and pools the two presentation orders:

  - ORN membrane noise A -- the stochastic-resonance drive (OR temperature noise
    off; PN/LN kept at their calibrated baseline unless --sole-source is given);
  - odor similarity rho -- the *angular* input difficulty (correlation of the two
    odors' binding vectors; see sr_similarity.md for the grounding);
  - concentration -- the *radial* input difficulty / intensity (sweeping it probes
    the sub- vs supra-threshold regimes SR theory cares about);
  - odor pair -- a random-effects replicate (the across-pair spread is the
    generalization error of the effect over odor identity).

One protocol is written per (pair, rho, concentration, order) and one simulation
per (pair, rho, concentration, noise, order). Pure numpy + file writes, so it runs
locally; copy the result to the cluster and submit with run_array.pbs (see RUNBOOK.md).
"""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np

from odor_math import cosine, correlated_partner, pearson, random_odor
from naming import ORDERS, protocol_name, simulation_name


def copy_base(base, dst):
    for sub in ("neuron_populations", "synapses"):
        out = dst / sub
        out.mkdir(parents=True, exist_ok=True)
        for f in (base / sub).glob("*.json"):
            if f.name != "schema.json":
                shutil.copy(f, out / f.name)


def patch_neurons(dst, sole_source):
    # OR: switch off the temperature-driven white-noise diffusion terms.
    or_path = dst / "neuron_populations" / "or.json"
    org = json.loads(or_path.read_text())
    for k in list(org["parameters"]):
        if k.startswith("D_"):
            org["parameters"][k] = 0.0
    or_path.write_text(json.dumps(org, indent=2))

    # ORN: drive the membrane noise from each simulation's `orn_noise`.
    noise_eval = ("eval 1: params['simulations']['simulation']['orn_noise']"
                  " / np.sqrt(params['simulations']['simulation']['dt'])")
    orn_path = dst / "neuron_populations" / "orn.json"
    orn = json.loads(orn_path.read_text())
    orn["parameters"]["noise_A"] = noise_eval
    orn_path.write_text(json.dumps(orn, indent=2))

    if sole_source:                               # secondary config: ORN is the only noise
        for pop in ("pn", "ln"):
            p = dst / "neuron_populations" / f"{pop}.json"
            j = json.loads(p.read_text())
            j["parameters"]["noise_A"] = 0.0
            p.write_text(json.dumps(j, indent=2))


def write_protocol(dst, name, odor_a, odor_b, concentration, activation, a_first=True):
    a = {"binding": odor_a.tolist(), "activation": activation}
    b = {"binding": odor_b.tolist(), "activation": activation}
    # Presentation order follows dict insertion order (first_protocol iterates the
    # odors in order). a_first=False lists odorB first so it is presented first, while
    # the *names* stay odorA/odorB so the analysis keys windows by odor identity, not
    # by time slot -- this is what makes order counterbalancing possible and removes
    # the first-vs-second-window (adaptation) confound.
    odors = {"odorA": a, "odorB": b} if a_first else {"odorB": b, "odorA": a}
    proto = {
        "num_odors": 2,
        "concentration_increases": 1,
        "connectivity_type": "homogeneous",
        "self_inhibition": False,
        "num_glomeruli": "eval 2: params['neuron_populations']['or']['n']",
        "num_channels": "eval 2: params['neuron_populations']['or']['num_channels']",
        "homogeneous": False,
        "concentration": {"start": concentration,
                          "dilution_factor": {"base": 10, "exponent": 0.25}},
        "event_duration": 3000.0,
        "resting_duration": 3000.0,
        "hill_exponential": 1.0,   # constant (a dict would randomize the drive per job)
        "odors": odors,
    }
    (dst / "protocols").mkdir(exist_ok=True)
    (dst / "protocols" / f"{name}.json").write_text(json.dumps(proto, indent=2))


def write_sim(dst, name, experiment, orn_noise, n_runs, dt=0.2):
    sim = {
        "dt": dt,
        "experiment_name": experiment,
        "experiment_type": "first_protocol",
        "batch": 50000,
        "n_runs": n_runs,
        "n_timesteps_to_pull_var": 100,
        "poll_spike_readings": False,
        "optimize_code": False,
        "generate_empty_state_push": False,
        "output_path": "/home/genn",
        "orn_noise": orn_noise,
        "poisson_input": False,
        "tracked_variables": {"or": ["ra"], "pn": ["spikes"]},
        "save": True,
        "sdf_sigma": 100,
    }
    (dst / "simulations").mkdir(exist_ok=True)
    (dst / "simulations" / f"{name}.json").write_text(json.dumps(sim, indent=2))


def _assert_unique_levels(values, label):
    """Reject duplicate numeric sweep levels that would alias in the analysis tables."""
    vals = [float(v) for v in values]
    if len(set(vals)) != len(vals):
        raise SystemExit(f"duplicate {label} levels are not allowed: {values}")


def validate_args(args):
    """Fail early on inputs that would create unusable or dangerous configs."""
    base = Path(args.base)
    dst = Path(args.out)
    if not base.is_dir():
        raise SystemExit(f"base data directory does not exist: {base}")
    for sub in ("neuron_populations", "synapses"):
        if not (base / sub).is_dir():
            raise SystemExit(f"base data directory is missing {sub}/: {base}")
    if dst.resolve() == base.resolve():
        raise SystemExit("--out must not be the same directory as --base (would delete the base)")

    if args.n_runs <= 0:
        raise SystemExit("--n-runs must be positive")
    if args.n_pairs <= 0:
        raise SystemExit("--n-pairs must be positive")
    if not np.isfinite(args.activation) or args.activation < 0:
        raise SystemExit("--activation must be finite and non-negative")

    checks = [
        ("rho", args.rhos, lambda x: np.isfinite(x) and 0.0 <= x <= 1.0,
         "finite and in [0, 1]"),
        ("concentration", args.concentrations, lambda x: np.isfinite(x) and x > 0.0,
         "finite and positive"),
        ("noise", args.noises, lambda x: np.isfinite(x) and x >= 0.0,
         "finite and non-negative"),
    ]
    for label, values, ok, requirement in checks:
        bad = [v for v in values if not ok(float(v))]
        if bad:
            raise SystemExit(f"{label} levels must be {requirement}; bad values: {bad}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--base", default="t_30_twenty_synapses",
                    help="existing data directory to copy neuron/synapse configs from")
    ap.add_argument("--out", default="data_sr", help="data directory to create")
    ap.add_argument("--concentrations", type=float, nargs="+", default=[3e-6],
                    help="odor concentrations to sweep (intensity / radial difficulty). Low is "
                         "near- or sub-threshold where SR is expected; high saturates the "
                         "receptors. Crossed with every pair and rho.")
    ap.add_argument("--activation", type=float, default=0.05)
    ap.add_argument("--n-runs", type=int, default=20, help="trials (noise realizations) per sim")
    ap.add_argument("--n-pairs", type=int, default=3,
                    help="random odor pairs per rho; the across-pair spread is the "
                         "generalization error of the effect over odor identity")
    ap.add_argument("--rhos", type=float, nargs="+", default=[0.0, 0.7, 0.9, 0.99],
                    help="target binding-vector correlations (similarity / angular difficulty); "
                         "keep a ~0 entry as the orthogonal positive control")
    ap.add_argument("--noises", type=float, nargs="+",
                    default=[0.0, 0.5, 1.0, 1.4, 2.0, 3.0, 4.0, 6.0],
                    help="ORN noise amplitudes A (the SR drive), centred on the calibrated "
                         "baseline 1.4; A=0 is the no-added-ORN-noise reference")
    ap.add_argument("--sole-source", action="store_true",
                    help="secondary config: also zero PN/LN noise so ORN is the only noise "
                         "source. Default (primary, headline) keeps PN/LN at baseline 1.4 so "
                         "the recurrent network stays in its tuned regime while ORN is swept.")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    _assert_unique_levels(args.rhos, "rho")
    _assert_unique_levels(args.concentrations, "concentration")
    _assert_unique_levels(args.noises, "noise")
    validate_args(args)

    base, dst = Path(args.base), Path(args.out)
    if dst.exists():
        shutil.rmtree(dst)
    copy_base(base, dst)
    patch_neurons(dst, sole_source=args.sole_source)

    rng = np.random.default_rng(args.seed)
    index = ["sim,pair,rho_target,rho_realized,cos_realized,binding_sep,concentration,orn_noise"]
    sim_names = []
    config = "sole-source" if args.sole_source else "primary (PN/LN at baseline 1.4)"

    # The odor pair is drawn once per (pair, rho) and reused at every concentration, so the
    # only thing concentration changes is the receptor drive -- intensity and similarity stay
    # cleanly separated. Concentration is an inner loop and consumes no rng, so the odors are
    # reproducible regardless of how many concentrations are swept.
    for pair in range(args.n_pairs):
        base_odor = random_odor(rng)
        for ri, rho in enumerate(args.rhos):
            partner = correlated_partner(base_odor, rho, rng)
            r_real, c_real = pearson(base_odor, partner), cosine(base_odor, partner)
            sep = float(np.linalg.norm(base_odor - partner))     # binding-space separation
            for ci, conc in enumerate(args.concentrations):
                for order in ORDERS:
                    a_first = order == "ab"
                    experiment = protocol_name(pair, ri, ci, order)
                    write_protocol(dst, experiment, base_odor, partner, conc,
                                   args.activation, a_first=a_first)
                    for ni, noise in enumerate(args.noises):
                        name = simulation_name(pair, ri, ci, ni, order)
                        write_sim(dst, name, experiment, noise, args.n_runs)
                        sim_names.append(name)
                        index.append(f"{name},{pair},{rho:.4f},{r_real:.4f},{c_real:.4f},"
                                     f"{sep:.4g},{conc:.2e},{noise:.4f}")

    (dst / "sim_list.txt").write_text("\n".join(sim_names) + "\n")
    (dst / "sim_index.csv").write_text("\n".join(index) + "\n")

    print(f"wrote {len(sim_names)} simulations to {dst}/")
    print(f"  {args.n_pairs} pairs x {len(args.rhos)} rho x {len(args.concentrations)} "
          f"concentration x {len(args.noises)} noise x 2 orders (counterbalanced)")
    print(f"  rho={args.rhos}  concentrations={args.concentrations}")
    print(f"  A={args.noises}  n_runs={args.n_runs}/order  config={config}")


if __name__ == "__main__":
    main()
