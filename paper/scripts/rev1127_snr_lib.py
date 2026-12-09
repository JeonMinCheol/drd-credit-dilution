"""Shared estimator for the simulator-free dilution test (revision 11/27, items R3, R4, R9, S7, S14, S20, S21).

Input: the Gram matrix G (K x K) of K = C * g group gradients (g groups of m environments per chunk, C chunks), as saved by
runs/smax/gref_smax.py --gram-out (key gram_<signal>), runs/smax/rev_dilution_smax.py and runs/mpe/rev_dilution_test.py.
Chunks are independent rollout bundles; groups in one chunk come from the same rollout call.

Estimator (identical to paper/scripts/agent_gram.py, which works from chunk sums of per-agent gradients):
  s_c = sum of the g group gradients of chunk c,  A[c, c'] = <s_c, s_c'>,  sq[c] = sum_k ||g_ck||^2
  ||E g||^2 = sum_{c != c'} w_c w_c' A[c, c'] / (g^2 * #pairs)       (pairs of DISTINCT chunks only -> unbiased)
  tr Var(g) = sum_c w_c sq[c] / (g * sum_c w_c) - ||E g||^2
  SNR = ||E g||^2 / tr Var(g)
w are chunk multiplicities: all ones for the point estimate, multinomial counts for a chunk bootstrap replicate. In a
replicate, every pair of copies of the same original chunk (including a copy with itself) is dropped: the numerator
subtracts sum_c w_c^2 A[c, c] and the pair count is (sum w)^2 - sum w^2. So duplicated chunks never contribute ||s_c||^2,
and the replicate is unbiased for ||E g||^2 given the resampled chunks. Intervals are percentile intervals.
"""
import numpy as np

BOOT = 2000


def chunk_mats(G, g):
    """Group Gram (K x K) -> chunk-sum Gram A (C x C) and per-chunk sum of squared group norms sq (C,)."""
    C = G.shape[0] // g
    assert C * g == G.shape[0], (G.shape, g)
    return G.reshape(C, g, C, g).sum((1, 3)), np.diag(G).reshape(C, g).sum(1)


def stats_w(A, sq, g, W):
    """W (R, C) chunk multiplicities -> (||E g||^2, tr Var g, SNR), each of shape (R,)."""
    W = np.atleast_2d(np.asarray(W, float))
    tot = W.sum(1)
    pairs = tot ** 2 - (W ** 2).sum(1)
    num = np.einsum("rc,cd,rd->r", W, A, W) - (W ** 2) @ np.diag(A)
    mm = num / (g * g * pairs)
    var = (W @ sq) / (g * tot) - mm
    return mm, var, mm / var


def boot_weights(C, rng, boot=BOOT):
    return np.stack([np.bincount(rng.integers(0, C, C), minlength=C) for _ in range(boot)]).astype(float)


def analyse(G, g, rng, boot=BOOT, W=None):
    """Point estimates and percentile 95% CIs of ||E g||^2, tr Var g and SNR from a group Gram."""
    A, sq = chunk_mats(G, g)
    C = A.shape[0]
    pm, pv, ps = (x[0] for x in stats_w(A, sq, g, np.ones((1, C))))
    if W is None:
        W = boot_weights(C, rng, boot)
    bm, bv, bs = stats_w(A, sq, g, W)
    q = lambda x: [float(v) for v in np.nanpercentile(x, [2.5, 97.5])]
    return dict(mean_sq=float(pm), var=float(pv), snr=float(ps), mean_sq_ci=q(bm), var_ci=q(bv), snr_ci=q(bs),
                p_mean_le0=float(np.mean(bm <= 0)), chunks=int(C), boot_snr=bs)


def noise_factor(bsnr):
    """sqrt(B SNR / (1 + B SNR)) of Eq. (5), 0 for B SNR <= 0."""
    x = np.maximum(np.asarray(bsnr, float), 0.0)
    return np.sqrt(x / (1 + x))


def verdict(snr_hi, B):
    """Dilution rule: diluted iff B * (upper 95% bound of SNR) < 1."""
    return "diluted" if B * snr_hi < 1 else "not diluted"


def majority(verdicts):
    """Setting verdict over actors: majority, a tie counts as diluted."""
    nd = sum(v == "diluted" for v in verdicts)
    return "diluted" if 2 * nd >= len(verdicts) else "not diluted"
