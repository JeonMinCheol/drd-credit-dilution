"""Per-agent gradient decomposition with bootstrap CIs from the chunk-level agent Grams saved by gref_smax.py --agent-var
--gram-out (files <stem>_agents_<signal>_<disc>.npz next to <stem>_<disc>.npz).

agent_gram[(c, i), (c', j)] = <s_ci, s_c'j>, with s_ci the sum over chunk c's G groups of agent i's gradient;
sq[c, k, i] = ||g_cki||^2 for group k of chunk c; gram_<signal> in <stem>_<disc>.npz holds the group-gradient Gram.
Groups in different chunks are independent, so every squared mean below uses only pairs of distinct chunks (unbiased, and
still unbiased under a chunk bootstrap when identical chunk indices are excluded as pairs).
usage: python agent_gram.py <stem> <disc> <signal>   e.g. results/gram_av_team20_s0_c2 gl team_gae
"""
import sys

import numpy as np


def load(stem, disc, signal):
    a = np.load(f"{stem}_agents_{signal}_{disc}.npz")
    g = np.load(f"{stem}_{disc}.npz")
    C, G, N = a["sq"].shape
    A = a["agent_gram"].reshape(C, N, C, N)
    return dict(A_tot=A.sum((1, 3)),                     # (C, C): <sum_i s_ci, sum_j s_c'j>
                A_diag=np.einsum("cidi->cd", A),          # (C, C): sum_i <s_ci, s_c'i>
                sq_agents=a["sq"].sum((1, 2)),            # (C,): sum over groups and agents of ||g_cki||^2
                sq_total=np.diag(g["gram_" + signal]).reshape(C, G).sum(1),  # (C,): sum over groups of ||g_ck||^2
                C=C, G=G, N=N)


def stats(d, w):
    """w: chunk multiplicities (bootstrap) -> dict of decomposition quantities per 16-env group."""
    G, N = d["G"], d["N"]
    W2, sw2 = w.sum() ** 2, (w ** 2).sum()
    pair = lambda M: (w @ M @ w - (w ** 2) @ np.diag(M)) / (G * G * (W2 - sw2))
    mu_tot = pair(d["A_tot"])           # ||sum_i E g_i||^2 (= ||E g||^2)
    mu_ag = pair(d["A_diag"])           # sum_i ||E g_i||^2
    K = w.sum() * G
    var_tot = (w @ d["sq_total"]) / K - mu_tot           # tr Var(g)
    var_ag = (w @ d["sq_agents"]) / K - mu_ag            # sum_i tr Var(g_i)
    return dict(mean_sq=mu_tot, agent_mean_sq=mu_ag, var=var_tot, sum_var=var_ag, cov_ratio=(var_tot - var_ag) / var_ag,
                snr=mu_tot / var_tot, rho=mu_tot / (N * mu_ag) if mu_ag > 0 else np.nan)


def analyse(stem, disc, signal, boot=2000, seed=0):
    d = load(stem, disc, signal)
    pt = stats(d, np.ones(d["C"]))
    rng = np.random.default_rng(seed)
    bs = [stats(d, np.bincount(rng.integers(0, d["C"], d["C"]), minlength=d["C"]).astype(float)) for _ in range(boot)]
    ci = {k: np.nanpercentile([b[k] for b in bs], [2.5, 97.5]).tolist() for k in pt}
    return pt, ci, float(np.mean([b["agent_mean_sq"] <= 0 for b in bs]))


if __name__ == "__main__":
    pt, ci, p0 = analyse(*sys.argv[1:4])
    for k, v in pt.items():
        print(f"{k:14s} {v:+.3e} [{ci[k][0]:+.3e}, {ci[k][1]:+.3e}]")
    print(f"P(sum_i ||E g_i||^2 <= 0) = {p0:.2f}")
