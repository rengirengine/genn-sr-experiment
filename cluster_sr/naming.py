"""Naming conventions for generated SR simulations.

The experiment's counterbalancing relies on a simple invariant:

``sr_p..._n..._ab`` and ``sr_p..._n..._ba`` are the same scientific condition
except for presentation order. Analysis groups them by stripping the trailing order
suffix. Centralising that convention keeps generator, audit, and dataset readers in
lockstep.
"""

from __future__ import annotations

import re

ORDER_AB = "ab"
ORDER_BA = "ba"
ORDERS = (ORDER_AB, ORDER_BA)
ORDER_RE = re.compile(r"_(ab|ba)$")


def order_of(sim_name: str) -> str:
    """Return ``'ab'`` / ``'ba'`` from a sim name, or ``'na'`` if absent."""
    match = ORDER_RE.search(str(sim_name))
    return match.group(1) if match else "na"


def condition_stem(sim_name: str) -> str:
    """Remove the trailing presentation-order suffix from a simulation name."""
    return ORDER_RE.sub("", str(sim_name))


def protocol_name(pair: int, rho_index: int, conc_index: int, order: str) -> str:
    """Protocol file stem for one pair/similarity/concentration/order."""
    return f"exp_p{pair}_r{rho_index}_c{conc_index}_{order}"


def simulation_name(pair: int, rho_index: int, conc_index: int, noise_index: int, order: str) -> str:
    """Simulation file stem for one pair/similarity/concentration/noise/order."""
    return f"sr_p{pair}_r{rho_index}_c{conc_index}_n{noise_index}_{order}"
