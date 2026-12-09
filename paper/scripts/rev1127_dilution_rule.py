"""Dilution rule applied to the Table II Grams, spread between actors and trend across N (slope of the SNR), interval-bounded
LRD / team SNR ratio, and bootstrap coverage at zero mean (sign-flipped groups).

Data: the 16-environment group-gradient Grams behind Table II and Fig. S1 (runs/smax/results/gram_av_* and gram_*_dual_*;
4 team-reward actors x 3 checkpoints x 3 team sizes, 32 chunks of 16 groups, gradient on every 4th step).
Rule: per actor, diluted iff B x (upper end of the 95%
percentile chunk-bootstrap interval of SNR) < 1, with B = training environments / 16 = 8; the setting verdict is the
majority over actors, ties count as diluted; primary cell: team GAE, gamma = 0.99, 50% of the budget (5M steps). These
Grams use every 4th step, so B = 32 (an upper bound on the effective batch if the skipped steps were independent) is
reported beside B = 8.
usage: python paper/scripts/rev1127_dilution_rule.py -> paper/generated/rev1127_dilution_rule.json
"""
import os as _os
_ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", ".."))  # repository root
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from rev1127_snr_lib import BOOT, analyse, boot_weights, chunk_mats, majority, noise_factor, stats_w, verdict  # noqa: E402

S = f"{_ROOT}/runs/smax/results"
OUT = f"{_ROOT}/paper/generated/rev1127_dilution_rule.json"
AVCI = f"{_ROOT}/paper/generated/agent_var_ci.json"
NS, SEEDS, CKS, DISCS, SIGS = (5, 10, 20), (0, 1, 2, 3), ("c1", "c2", "c3"), ("gamma", "gl"), ("team_gae", "lrd_gae")
STEP = {"c1": "5M", "c2": "7.5M", "c3": "10M"}
FLIPS = int(os.environ.get("REV_FLIPS", 100))


def stem(n, s, c):  # as in paper/scripts/agent_var_ci.py
    if s in (0, 1):
        tag = f"team{n}_s{s}_{c}"
        return f"{S}/gram_av_{tag}" if os.path.exists(f"{S}/gram_av_{tag}_gl.npz") else f"{S}/gram_{tag}_dual"
    return f"{S}/gram_av_teamB{n}_s{s}_{c}"


def glm_log(y, X, iters=200):
    """Log-link quasi-likelihood fit: solves sum_i x_i (y_i - exp(x_i b)) = 0 (Poisson score equations, which allow
    negative y_i as long as the fitted means stay positive). If the solution does not exist (e.g. the observations at one
    team size sum to <= 0), Newton diverges; the slope is then returned as +inf or -inf in the direction of divergence."""
    pos = y[y > 0]
    b0 = np.log(max(y.mean(), (pos.mean() if len(pos) else 1e-6) * 1e-3))
    b = np.linalg.lstsq(X, np.full(len(y), b0), rcond=None)[0]
    for _ in range(iters):
        mu = np.exp(np.clip(X @ b, -700, 700))
        sc = X.T @ (y - mu)
        J = X.T @ (X * mu[:, None])
        try:
            step = np.linalg.solve(J, sc)
        except np.linalg.LinAlgError:
            break
        step = np.clip(step, -2, 2)
        b = b + step
        if np.max(np.abs(step)) < 1e-10:
            return b
        if abs(b[-1]) > 50:
            break
    b[-1] = np.sign(b[-1]) * np.inf
    return b


def main():
    t0 = time.time()
    res, flipres = {}, {}
    W_cache = {}
    for n in NS:
        for s in SEEDS:
            for c in CKS:
                st = stem(n, s, c)
                for di, disc in enumerate(DISCS):
                    d = np.load(f"{st}_{disc}.npz")
                    g = int(d["groups_per_chunk"])
                    C = d["gram_team_gae"].shape[0] // g
                    rng = np.random.default_rng([n, s, CKS.index(c), di])
                    W = boot_weights(C, rng)  # one set of chunk weights per actor-checkpoint-discount: paired across signals
                    W_cache[(n, s, c, disc)] = W
                    for sig in SIGS:
                        r = analyse(d[f"gram_{sig}"], g, None, W=W)
                        res[(n, s, c, disc, sig)] = r
    print(f"estimates done [{time.time() - t0:.0f}s]", flush=True)

    # cross-check against the Fig. S1 / Table II numbers (agent Grams, other bootstrap draws)
    av = json.load(open(AVCI))
    dev_pt, dev_ci, old_rule_mismatch = 0.0, 0.0, []
    for (n, s, c, disc, sig), r in res.items():
        a = av[f"{n}|{s}|{c}|{disc}|{sig}"]
        dev_pt = max(dev_pt, abs(r["snr"] - a["snr"]) / max(abs(a["snr"]), 1e-12))
        scale = max(abs(a["snr_ci"][1] - a["snr_ci"][0]), 1e-12)
        dev_ci = max(dev_ci, max(abs(r["snr_ci"][0] - a["snr_ci"][0]), abs(r["snr_ci"][1] - a["snr_ci"][1])) / scale)
        if (r["mean_sq_ci"][0] > 0) != (a["mean_sq_ci"][0] > 0):
            old_rule_mismatch.append(f"{n}|{s}|{c}|{disc}|{sig}")
    out = dict(rule="diluted iff B * SNR_upper95 < 1; majority over actors, ties diluted; primary: team GAE, gamma, 50% budget",
               check=dict(max_rel_dev_snr_point=dev_pt, max_dev_ci_endpoint_over_ci_width=dev_ci,
                          old_rule_flips_vs_table_ii=old_rule_mismatch))
    print(f"cross-check vs agent_var_ci.json: max rel. dev. of SNR point {dev_pt:.2e}, CI endpoints {dev_ci:.3f} x width, "
          f"old-rule (interval of ||Eg||^2 excludes 0) flips: {old_rule_mismatch}")

    # ---------------- R3/R9: verdict table (Table II successor)
    table = {}
    print("\nR3/R9 verdicts, team GAE (diluted actors of 4, B=8 | B=32; setting verdict; max B*SNR_hi over actors at B=8)")
    for sig in SIGS:
        for n in NS:
            for disc in DISCS:
                for c in CKS:
                    rows = [res[(n, s, c, disc, sig)] for s in SEEDS]
                    U8 = [8 * r["snr_ci"][1] for r in rows]
                    U32 = [32 * r["snr_ci"][1] for r in rows]
                    v8 = [verdict(r["snr_ci"][1], 8) for r in rows]
                    v32 = [verdict(r["snr_ci"][1], 32) for r in rows]
                    cell = dict(U8=U8, U32=U32, nf_hi_B8=noise_factor(U8).tolist(), n_diluted_B8=sum(v == "diluted" for v in v8),
                                n_diluted_B32=sum(v == "diluted" for v in v32), verdict_B8=majority(v8), verdict_B32=majority(v32),
                                old_rule_resolvable=sum(r["mean_sq_ci"][0] > 0 for r in rows),
                                snr_median=float(np.median([r["snr"] for r in rows])))
                    cell["verdict"] = cell["verdict_B8"] if cell["verdict_B8"] == cell["verdict_B32"] else "indeterminate"
                    table[f"{sig}|{n}|{disc}|{c}"] = cell
            if sig == "team_gae":
                for disc in DISCS:
                    print(f"  {sig} {n:2d}u {disc:5s} " + "  ".join(
                        f"{STEP[c]}: {table[f'{sig}|{n}|{disc}|{c}']['n_diluted_B8']}/4|{table[f'{sig}|{n}|{disc}|{c}']['n_diluted_B32']}/4 "
                        f"{table[f'{sig}|{n}|{disc}|{c}']['verdict'][:4]} (maxU8 {max(table[f'{sig}|{n}|{disc}|{c}']['U8']):.3f})" for c in CKS))
    for n in NS:
        cell = table[f"lrd_gae|{n}|gamma|c1"]
        print(f"  (LRD+GAE, for comparison) {n}u gamma 5M: diluted {cell['n_diluted_B8']}/4 at B=8, max U8 {max(cell['U8']):.3f}")
    out["table"] = table
    prim = {n: table[f"team_gae|{n}|gamma|c1"] for n in NS}
    out["primary"] = {n: dict(verdict=prim[n]["verdict"], n_diluted_B8=prim[n]["n_diluted_B8"], n_diluted_B32=prim[n]["n_diluted_B32"],
                              max_U8=max(prim[n]["U8"]), max_U32=max(prim[n]["U32"]), max_nf_hi_B8=max(prim[n]["nf_hi_B8"]))
                      for n in NS}
    allc = [v for k, v in table.items() if k.startswith("team_gae|")]
    out["team_cells_diluted_B8"] = f"{sum(v['verdict_B8'] == 'diluted' for v in allc)}/{len(allc)}"
    out["team_cells_diluted_B32"] = f"{sum(v['verdict_B32'] == 'diluted' for v in allc)}/{len(allc)}"
    out["team_actor_cells_diluted_B8"] = f"{sum(v['n_diluted_B8'] for v in allc)}/{4 * len(allc)}"
    out["team_actor_cells_diluted_B32"] = f"{sum(v['n_diluted_B32'] for v in allc)}/{4 * len(allc)}"
    out["team_max_U8"] = max(max(v["U8"]) for v in allc)
    out["team_max_U32"] = max(max(v["U32"]) for v in allc)
    print(f"  all team cells diluted: B=8 {out['team_cells_diluted_B8']}, B=32 {out['team_cells_diluted_B32']}; actor-cells "
          f"{out['team_actor_cells_diluted_B8']} / {out['team_actor_cells_diluted_B32']}; largest U: {out['team_max_U8']:.3f} (B=8), "
          f"{out['team_max_U32']:.3f} (B=32)")

    # ---------------- S7: between-actor spread and trend across N
    print("\nS7: SNR (x1e-3) per team size: median [min, max] over 4 actors; between-actor SD / RMS within-actor bootstrap SE")
    spread = {}
    for sig in SIGS:
        for disc in DISCS:
            for c in CKS:
                for n in NS:
                    rows = [res[(n, s, c, disc, sig)] for s in SEEDS]
                    v = np.array([r["snr"] for r in rows])
                    se = np.array([np.std(r["boot_snr"], ddof=1) for r in rows])
                    spread[f"{sig}|{disc}|{c}|{n}"] = dict(median=float(np.median(v)), min=float(v.min()), max=float(v.max()),
                                                           sd_between=float(v.std(ddof=1)), rms_se_within=float(np.sqrt(np.mean(se ** 2))))
                print(f"  {sig:8s} {disc:5s} {STEP[c]:4s} " + "  ".join(
                    f"{n}u {1e3 * spread[f'{sig}|{disc}|{c}|{n}']['median']:.2f} [{1e3 * spread[f'{sig}|{disc}|{c}|{n}']['min']:.2f}, "
                    f"{1e3 * spread[f'{sig}|{disc}|{c}|{n}']['max']:.2f}] sd/se {spread[f'{sig}|{disc}|{c}|{n}']['sd_between'] / spread[f'{sig}|{disc}|{c}|{n}']['rms_se_within']:.1f}"
                    for n in NS))
    out["spread"] = spread
    rngb = np.random.default_rng(7)
    trend = {}
    logN = np.log(np.array(NS, float))

    def fit_trend(sig, disc, cks, idx):  # idx[n] = actor indices (resampled) -> slope of log E SNR on log N
        y, X = [], []
        for ci, c in enumerate(cks):
            for k, n in enumerate(NS):
                for s in idx[n]:
                    y.append(res[(n, SEEDS[s], c, disc, sig)]["snr"])
                    X.append([1.0 if j == ci else 0.0 for j in range(len(cks))] + [logN[k]])
        b = glm_log(np.array(y), np.array(X))
        return b[-1]
    print("\nS7: slope b in E[SNR] ~ N^b (log-link fit, cluster bootstrap over actors within team size, 2000 replicates)")
    for sig in SIGS:
        for disc in DISCS:
            for cks in [(c,) for c in CKS] + [CKS]:
                lab = STEP[cks[0]] if len(cks) == 1 else "pooled (checkpoint intercepts)"
                full = {n: [0, 1, 2, 3] for n in NS}
                b = fit_trend(sig, disc, cks, full)
                bs = np.array([fit_trend(sig, disc, cks, {n: list(rngb.integers(0, 4, 4)) for n in NS}) for _ in range(BOOT)])
                lo, hi = np.quantile(bs, [0.025, 0.975], method="inverted_cdf")  # order statistics: +-inf allowed
                trend[f"{sig}|{disc}|{lab}"] = dict(slope=float(b), ci=[float(lo), float(hi)], frac_neg_inf=float(np.mean(bs == -np.inf)),
                                                    frac_pos_inf=float(np.mean(bs == np.inf)))
                print(f"  {sig:8s} {disc:5s} {lab:30s} b = {b:+.2f} [{lo:+.2f}, {hi:+.2f}]  (no finite fit: {np.mean(bs == -np.inf):.1%} -> -inf, "
                      f"{np.mean(bs == np.inf):.1%} -> +inf)")
    out["trend"] = trend

    # ---------------- S14: LRD / team SNR ratio from interval end points at 20 units
    print("\nS14: 20-unit LRD/team SNR ratio. Per actor: LRD point / team upper; LRD lower / team upper; paired-bootstrap 2.5% quantile")
    ratio = {}
    for disc in DISCS:
        for c in CKS:
            per = []
            for s in SEEDS:
                rt, rl = res[(20, s, c, disc, "team_gae")], res[(20, s, c, disc, "lrd_gae")]
                bt, bl = rt["boot_snr"], rl["boot_snr"]
                rb = np.where(bt > 0, bl / np.where(bt > 0, bt, 1.0), np.inf)
                per.append(dict(point_over_hi=rl["snr"] / rt["snr_ci"][1], lo_over_hi=rl["snr_ci"][0] / rt["snr_ci"][1],
                                paired_q025=float(np.percentile(rb, 2.5)), team_hi=rt["snr_ci"][1], lrd=rl["snr"], lrd_lo=rl["snr_ci"][0]))
            med_l = float(np.median([p["lrd"] for p in per]))
            max_th = float(max(p["team_hi"] for p in per))
            cell = dict(per_actor=per, median_lrd_over_max_team_hi=med_l / max_th,
                        min_actor_lo_over_hi=float(min(p["lo_over_hi"] for p in per)),
                        min_actor_point_over_hi=float(min(p["point_over_hi"] for p in per)),
                        min_actor_paired_q025=float(min(p["paired_q025"] for p in per)),
                        median_actor_lo_over_hi=float(np.median([p["lo_over_hi"] for p in per])),
                        old_median_ratio=med_l / float(np.median([res[(20, s, c, disc, "team_gae")]["snr"] for s in SEEDS])))
            # batch argument: team noise factor at 4x the batch (B = 32) vs LRD at B = 8
            cell["team_nf_hi_B32"] = float(max(noise_factor(32 * p["team_hi"]) for p in per))
            cell["lrd_nf_lo_B8"] = float(min(noise_factor(8 * p["lrd_lo"]) for p in per))
            ratio[f"{disc}|{c}"] = cell
            print(f"  {disc:5s} {STEP[c]:4s} median LRD / max team upper = {cell['median_lrd_over_max_team_hi']:.1f}; per-actor min: "
                  f"point/upper {cell['min_actor_point_over_hi']:.1f}, lower/upper {cell['min_actor_lo_over_hi']:.1f}, paired q2.5 "
                  f"{cell['min_actor_paired_q025']:.1f} (old median ratio {cell['old_median_ratio']:.0f}); team nf_hi at B=32 "
                  f"{cell['team_nf_hi_B32']:.3f} vs LRD nf_lo at B=8 {cell['lrd_nf_lo_B8']:.3f}")
    out["ratio"] = ratio

    # ---------------- S21: coverage at zero mean with sign-flipped group gradients
    if FLIPS == 0 and os.path.exists(OUT):  # reuse the coverage check of the previous run (it takes ~20 min)
        out["coverage"] = json.load(open(OUT))["coverage"]
        print("\nS21: coverage reused from", OUT, {k: v for k, v in out["coverage"].items() if k != "per_cell"})
    else:
        print(f"\nS21: coverage of the 95% percentile chunk-bootstrap interval of ||E g||^2 at zero mean ({FLIPS} sign flips per cell)")
        rngf = np.random.default_rng(11)
        cov = {}
        for (n, s, c, disc), W in W_cache.items():
            d = np.load(f"{stem(n, s, c)}_{disc}.npz")
            g = int(d["groups_per_chunk"])
            for sig in SIGS:
                G = d[f"gram_{sig}"]
                K = G.shape[0]
                inside = above = below = inside_naive = above_naive = 0
                for _ in range(FLIPS):
                    e = rngf.choice([-1.0, 1.0], K)
                    A, sq = chunk_mats(G * np.outer(e, e), g)
                    Wf = boot_weights(A.shape[0], rngf)
                    bm = stats_w(A, sq, g, Wf)[0]
                    lo, hi = np.percentile(bm, [2.5, 97.5])
                    inside += lo <= 0 <= hi
                    above += lo > 0
                    below += hi < 0
                    # naive variant: drops only a resampled position paired with itself, keeps pairs of copies of one chunk
                    tot = Wf.sum(1)
                    bn = (np.einsum("rc,cd,rd->r", Wf, A, Wf) - Wf @ np.diag(A)) / (g * g * (tot ** 2 - tot))
                    ln, hn = np.percentile(bn, [2.5, 97.5])
                    inside_naive += ln <= 0 <= hn
                    above_naive += ln > 0
                cov[f"{n}|{s}|{c}|{disc}|{sig}"] = dict(coverage=inside / FLIPS, false_pos=above / FLIPS, below=below / FLIPS,
                                                         coverage_naive=inside_naive / FLIPS, false_pos_naive=above_naive / FLIPS)
        allcov = np.array([v["coverage"] for v in cov.values()])
        fp = np.array([v["false_pos"] for v in cov.values()])
        nv = np.array([v["coverage_naive"] for v in cov.values()])
        out["coverage"] = dict(cells=len(cov), flips_per_cell=FLIPS, pooled_coverage=float(allcov.mean()),
                               pooled_false_resolvable=float(fp.mean()), pooled_upper_below_zero=float(np.mean([v["below"] for v in cov.values()])),
                               min_cell_coverage=float(allcov.min()), pooled_coverage_naive=float(nv.mean()),
                               pooled_false_resolvable_naive=float(np.mean([v["false_pos_naive"] for v in cov.values()])),
                               by_signal={sig: float(np.mean([v["coverage"] for k, v in cov.items() if k.endswith(sig)])) for sig in SIGS},
                               by_n={n: float(np.mean([v["coverage"] for k, v in cov.items() if k.startswith(f"{n}|")])) for n in NS},
                               per_cell=cov)
        se = np.sqrt(allcov.mean() * (1 - allcov.mean()) / allcov.size / FLIPS)
        print(f"  pooled coverage {allcov.mean():.3f} (MC s.e. {se:.3f}, {allcov.size} cells x {FLIPS} flips), interval above zero "
              f"{fp.mean():.3f}, below zero {out['coverage']['pooled_upper_below_zero']:.3f}, worst cell {allcov.min():.2f}; "
              f"naive variant (keeps pairs of copies): coverage {nv.mean():.3f}, above zero {out['coverage']['pooled_false_resolvable_naive']:.3f}")
        print(f"  by signal {out['coverage']['by_signal']}, by team size {out['coverage']['by_n']}")

    for r in res.values():
        r.pop("boot_snr")
    out["estimates"] = {"|".join(map(str, k)): v for k, v in res.items()}
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(out, open(OUT, "w"), indent=1)
    print(f"saved {OUT} [{time.time() - t0:.0f}s]")


if __name__ == "__main__":
    main()
