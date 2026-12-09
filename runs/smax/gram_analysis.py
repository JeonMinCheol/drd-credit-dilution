"""Offline statistics for gref_smax.py runs saved with --gram-out (gradient check (a)).

Every statistic of gref_smax.stats() is bilinear in the group gradients, so the Gram matrices reproduce it exactly:
  ref_gram (Kr, Kr)   reference group gradients (team_q in --fast-gae mode), groups_per_chunk per chunk
  gram_X  (Ke, Ke)    eval group gradients of signal X
  cross_X (Ke, Kr)    eval X groups . reference groups
Reports
  1. the full-reference align of each signal and align(X) - align(team_gae), split as in gref_smax (first half of groups / rest)
  2. CIs from a bootstrap over independent rollout bundles (chunks) of both the eval and the reference phase
  3. the same with the reference subsampled to --sub-chunks chunks (e.g. the size of another seed's reference)
usage: python gram_analysis.py results/gram_team20_s0_c2_gammafast.npz --sub-chunks 182 --out results/gram_team20_s0_c2_gammafast_analysis.json
"""
import argparse
import json

import numpy as np


def chunk_sum(M, g, axis):  # sum consecutive blocks of g rows (axis 0) or columns (axis 1)
    if axis == 0:
        return M.reshape(M.shape[0] // g, g, *M.shape[1:]).sum(1)
    return M.reshape(M.shape[0], M.shape[1] // g, g).sum(2)


def align(G, C, w, a, b, Rc, g, m, n):
    """G (Ke, Ke) eval Gram, C (Ke, Cr) eval . reference-chunk sums, w (Ke,) eval group multiplicities,
    a, b (Cr,) reference chunk multiplicities of the two halves, Rc (Cr, Cr) chunk-summed reference Gram."""
    K = w.sum()
    mm_raw = w @ G @ w / K ** 2                      # ||mu||^2
    S = (w @ np.diag(G) - K * mm_raw) / (K - 1)      # trace covariance of one group gradient
    na, nb = a.sum() * g, b.sum() * g                # reference groups in each half
    rr = a @ Rc @ b / (na * nb)
    num = (w @ C @ a / (K * na) + w @ C @ b / (K * nb)) / 2
    mm = mm_raw - S / K
    return num / np.sqrt((mm + S * m / n) * rr) if rr > 0 else np.nan


def main():
    p = argparse.ArgumentParser()
    p.add_argument("gram")
    p.add_argument("--sub-chunks", type=int, default=0, help="also subsample the reference to this many chunks")
    p.add_argument("--boot", type=int, default=2000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="")
    args = p.parse_args()
    d = np.load(args.gram)
    g, m, n = int(d["groups_per_chunk"]), int(d["m"]), int(d["n_batch"])
    names = [k[5:] for k in d.files if k.startswith("gram_")]
    Kr, Ke = d["ref_gram"].shape[0], d["gram_" + names[0]].shape[0]
    Cr, Ce = Kr // g, Ke // g
    Rc = chunk_sum(chunk_sum(d["ref_gram"], g, 0), g, 1)
    Cs = {x: chunk_sum(d["cross_" + x], g, 1) for x in names}
    Gs = {x: d["gram_" + x] for x in names}
    rng = np.random.default_rng(args.seed)
    out = dict(gram=args.gram, ref_chunks=Cr, eval_chunks=Ce, groups_per_chunk=g)

    # 1. point estimates. gref_smax splits the reference at group Kr // 2; with an odd chunk count that falls mid-chunk,
    # so the point estimate here uses the exact group split (group-level matrices), the bootstrap uses chunk halves.
    h = Kr // 2
    wa, wb = np.r_[np.ones(h), np.zeros(Kr - h)], np.r_[np.zeros(h), np.ones(Kr - h)]
    one = np.ones(Ke)
    R = d["ref_gram"]
    point = {}
    for x in names:
        C = d["cross_" + x]
        K = Ke
        mm_raw = Gs[x].sum() / K ** 2
        S = (np.trace(Gs[x]) - K * mm_raw) / (K - 1)
        rr = wa @ R @ wb / (h * (Kr - h))
        num = (one @ C @ wa / (K * h) + one @ C @ wb / (K * (Kr - h))) / 2
        point[x] = float(num / np.sqrt((mm_raw - S / K + S * m / n) * rr))
    out["point"] = point
    out["point_minus_team_gae"] = {x: point[x] - point["team_gae"] for x in names}
    out["ref_agreement"] = float(wa @ R @ wb / np.sqrt((wa @ R @ wa) * (wb @ R @ wb)))

    def boot(sub):
        res = {x: [] for x in names}
        for _ in range(args.boot):
            ch = rng.permutation(Cr)[:sub] if sub else np.arange(Cr)
            half = len(ch) // 2
            a = np.bincount(rng.choice(ch[:half], half), minlength=Cr).astype(float)
            b = np.bincount(rng.choice(ch[half:], len(ch) - half), minlength=Cr).astype(float)
            w = np.repeat(np.bincount(rng.integers(0, Ce, Ce), minlength=Ce), g).astype(float)
            for x in names:
                res[x].append(align(Gs[x], Cs[x], w, a, b, Rc, g, m, n))
        res = {x: np.array(v) for x, v in res.items()}
        summ = {}
        for x in names:
            dlt = res[x] - res["team_gae"]
            summ[x] = dict(align_ci=np.nanpercentile(res[x], [2.5, 97.5]).tolist(),
                           minus_team_gae_ci=np.nanpercentile(dlt, [2.5, 97.5]).tolist(),
                           minus_team_gae_median=float(np.nanmedian(dlt)), p_minus_team_gae_le0=float(np.nanmean(dlt <= 0)))
        return summ

    out["boot_full"] = boot(0)
    if args.sub_chunks:
        out["boot_sub"] = boot(args.sub_chunks)
        # reference precision alone: point estimates over random subsamples (no eval resampling)
        pts = []
        for _ in range(args.boot):
            ch = rng.permutation(Cr)[:args.sub_chunks]
            half = len(ch) // 2
            a = np.bincount(ch[:half], minlength=Cr).astype(float)
            b = np.bincount(ch[half:], minlength=Cr).astype(float)
            pts.append(align(Gs["lrd_gae"], Cs["lrd_gae"], np.ones(Ke), a, b, Rc, g, m, n)
                       - align(Gs["team_gae"], Cs["team_gae"], np.ones(Ke), a, b, Rc, g, m, n))
        pts = np.array(pts)
        out["sub_point_lrd_gae_minus_team_gae"] = dict(median=float(np.median(pts)), q=np.percentile(pts, [2.5, 97.5]).tolist(),
                                                       p_le0=float(np.mean(pts <= 0)))
    for x in names:
        line = f"[{x:8s}] align {point[x]:.3f}  minus team_gae {out['point_minus_team_gae'][x]:+.3f} " \
               f"full-ref chunk CI {np.round(out['boot_full'][x]['minus_team_gae_ci'], 3).tolist()}"
        if args.sub_chunks:
            line += f"  sub-ref ({args.sub_chunks}) CI {np.round(out['boot_sub'][x]['minus_team_gae_ci'], 3).tolist()}" \
                    f" P(<=0) {out['boot_sub'][x]['p_minus_team_gae_le0']:.3f}"
        print(line)
    if args.sub_chunks:
        print("reference subsampling only (lrd_gae - team_gae):", out["sub_point_lrd_gae_minus_team_gae"])
    print(f"reference agreement {out['ref_agreement']:.3f}")
    if args.out:
        json.dump(out, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
