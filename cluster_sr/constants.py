"""Single source of truth for the SR experiment's fixed quantities.

Every other module in ``cluster_sr/`` imports its architecture/calibration constants
from here so the numbers can never drift apart between the generator, the readout, the
config audit, and the acceptance gate. Keep this module dependency-free (stdlib only)
so it is safe to import everywhere, including inside the BeeGenn container.

These mirror Fantoni's published antennal-lobe model (do not change them without also
regenerating the configs and re-running the acceptance gate).
"""

# --- Antennal-lobe architecture (per Fantoni's model) --------------------------------
N_GLOM = 160            # glomeruli (one "channel" of the odor image)
ORN_PER_GLOM = 60       # olfactory receptor neurons per glomerulus
PN_PER_GLOM = 5         # projection neurons per glomerulus (the readout population)
LN_PER_GLOM = 25        # local (inhibitory) neurons per glomerulus

N_ORN = N_GLOM * ORN_PER_GLOM     # 9600
N_PN = N_GLOM * PN_PER_GLOM       # 800  (the PN feature dimension we decode)
N_LN = N_GLOM * LN_PER_GLOM       # 4000

# ORN->PN and ORN->LN are sparse: each post neuron draws this many ORNs (with
# replacement) from its own glomerulus. Mirrors ``n_pre`` in the synapse JSONs
# (``data_*/synapses/orn_{pn,ln}.json``) and the fixed-connectivity precompute.
N_PRE = 12

# Expected explicit edge counts of the frozen ORN wiring, used by the acceptance gate to
# reject a build where duplicate sparse edges were silently collapsed or a projection was
# left uninitialised. (Duplicates from drawing the same ORN twice are kept on purpose.)
EXPECTED_EDGES = {
    "orn_pn": N_PN * N_PRE,       # 9600
    "orn_ln": N_LN * N_PRE,       # 48000
}

# --- Stimulus / readout calibration --------------------------------------------------
# Fixed PEAK binding rate for every odor. Fantoni's model drew the peak as 10**N(1.5,0.5)
# (a ~40x spread across pairs), so at one concentration different pairs sat at wildly
# different receptor operating points (some near-silent, some saturated). That confounds
# the concentration (intensity) axis with odor identity and dilutes any SR effect by
# averaging pairs in different regimes. Fixing the peak makes concentration the SOLE
# intensity axis and puts every pair at the same threshold-crossing point. Calibrate this
# against the pilot: the low concentration should sit near/just sub-threshold and the high
# one clearly supra-threshold (~20 centred the 1e-6..8e-6 sweep on threshold).
PEAK_BINDING = 20.0

# Baseline membrane-noise amplitude the network was tuned at (PN/LN stay here in the
# primary config while ORN noise is swept; A=0 means no *added* ORN noise on top).
BASELINE_NOISE = 1.4

# Onset transient dropped from the start of each 3 s odor window before computing rates.
SETTLE_MS = 1000.0
