#!/usr/bin/env python3
"""Local (numpy-only) validation of the fixed ORN->{PN,LN} connectivity precompute.

Mirrors the helper in cluster_sr/simulation_patched.py. Runs on the Mac (no GeNN),
so the wiring logic can be checked before any cluster round-trip. Confirms that the
deterministic draw (a) lands every synapse inside the post neuron's own glomerulus,
(b) is bit-identical across calls with the same seed and differs across seeds,
(c) reproduces the stock col_build_code statistics (n_pre draws with replacement,
multiplicity kept), and (d) is shaped as parallel (pre, post) edge arrays.
"""

import numpy as np


def within_glomerulus_draw(n_post, n_trg, n_orn, n_pre, seed):
    """Deterministic replica of the stock orn_pn / orn_ln col_build_code.

    The stock snippet, for each post neuron (column), connects `n_pre` ORNs drawn
    uniformly *with replacement* from the `n_orn` ORNs of the post neuron's
    glomerulus, where glomerulus = id_post // n_trg and the ORN block starts at
    n_orn * glomerulus. The stock draw uses GeNN's RNG, so it is redrawn on every
    build; here it is drawn ONCE from a seeded numpy Generator so the wiring is
    frozen across runs. Multiplicity (the same ORN drawn twice -> two parallel
    synapses, i.e. double conductance) is preserved to match the stock network.

    Returns parallel uint32 arrays (pre_indices, post_indices) of length
    n_post * n_pre, suitable for SynapseGroup.set_sparse_connections.
    """
    rng = np.random.default_rng(seed)
    post = np.repeat(np.arange(n_post, dtype=np.uint32), n_pre)
    glo = np.arange(n_post, dtype=np.int64) // n_trg          # glomerulus of each post neuron
    offset = n_orn * glo                                      # base ORN index of that glomerulus
    tid = rng.integers(0, n_orn, size=(n_post, n_pre))        # within-glomerulus ORN, with replacement
    pre = (offset[:, None] + tid).astype(np.uint32).ravel()
    return pre, post


def check(name, n_post, n_trg, n_orn, n_pre):
    pre, post = within_glomerulus_draw(n_post, n_trg, n_orn, n_pre, seed=0)

    # (d) shape: parallel edge arrays of length n_post * n_pre
    assert pre.shape == post.shape == (n_post * n_pre,), (name, "shape", pre.shape)

    # (a) every synapse lands inside the post neuron's own glomerulus
    glo_post = post.astype(np.int64) // n_trg
    glo_pre = pre.astype(np.int64) // n_orn
    assert np.array_equal(glo_post, glo_pre), (name, "glomerulus containment violated")
    assert pre.min() >= 0 and pre.max() < n_orn * (n_post // n_trg), (name, "pre out of range")

    # (c) exactly n_pre draws per post neuron, <= n_pre distinct (replacement)
    counts = np.bincount(post, minlength=n_post)
    assert np.all(counts == n_pre), (name, "wrong number of draws per post")
    distinct = np.array([np.unique(pre[post == p]).size for p in range(0, n_post, max(1, n_post // 50))])
    assert np.all(distinct <= n_pre) and np.any(distinct < n_pre), (name, "replacement multiplicity missing")

    # (b) determinism: same seed -> identical; different seed -> different
    pre2, post2 = within_glomerulus_draw(n_post, n_trg, n_orn, n_pre, seed=0)
    assert np.array_equal(pre, pre2) and np.array_equal(post, post2), (name, "non-deterministic for same seed")
    pre3, _ = within_glomerulus_draw(n_post, n_trg, n_orn, n_pre, seed=1)
    assert not np.array_equal(pre, pre3), (name, "seed had no effect")

    mean_distinct = np.mean([np.unique(pre[post == p]).size for p in range(min(n_post, 400))])
    print(f"  {name}: {pre.size} synapses over {n_post} post neurons, "
          f"~{mean_distinct:.2f}/{n_pre} distinct ORNs per post (rest are doubled) — OK")


def main():
    # counts for or.n = 160: orn = 160*60 = 9600, pn = 160*5 = 800, ln = 160*25 = 4000
    OR_N, N_ORN_PER_GLO, N_PRE = 160, 60, 12
    print("Fixed ORN connectivity precompute — local checks")
    check("orn_pn", n_post=OR_N * 5, n_trg=5, n_orn=N_ORN_PER_GLO, n_pre=N_PRE)
    check("orn_ln", n_post=OR_N * 25, n_trg=25, n_orn=N_ORN_PER_GLO, n_pre=N_PRE)
    print("ALL PASS")


if __name__ == "__main__":
    main()
