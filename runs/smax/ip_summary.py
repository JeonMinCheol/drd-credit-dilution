"""Inner product and cosine between the expected gradients of team GAE and DRD GAE on the frozen 5- and 10-unit actors.
Reads results/gram_ip_<tag>_rep_{gl,gamma}.npz (gref_smax.py --agent-var --rep --gram-out, which saves xgram_team_gae_lrd_gae).
Group gradients are independent across groups, so sum_{i != j} <g_T,i, g_D,j> / (K (K - 1)) is unbiased for <E g_T, E g_D>; the same off-diagonal
mean of each estimator's own Gram is unbiased for its ||E g||^2. Per actor: cosine and the projection <E g_D, E g_T> / ||E g_T||^2, with a
delete-one-chunk jackknife s.e. (actors whose ||E g||^2 is within 2 s.e. of zero are left out); per team size and discount: mean over actors with a 95% cluster-bootstrap interval over training runs.
usage (in runs/smax): python ip_summary.py  ->  results/gref_ip_summary.json"""
import glob
import json
import re

import numpy as np


def offdiag_mean(A, idx):
    B = A[np.ix_(idx, idx)]
    return (B.sum() - np.trace(B)) / (len(idx) * (len(idx) - 1))


def measures(z, idx):
    tt, dd = offdiag_mean(z["gram_team_gae"], idx), offdiag_mean(z["gram_lrd_gae"], idx)
    td = offdiag_mean(z["xgram_team_gae_lrd_gae"], idx)
    return dict(cos=td / np.sqrt(tt * dd) if tt > 0 and dd > 0 else np.nan, proj=td / tt if tt > 0 else np.nan, tt=tt, dd=dd, td=td)


def actor(path):
    z = np.load(path)
    K, G = z["gram_team_gae"].shape[0], int(z["groups_per_chunk"])
    full = measures(z, np.arange(K))
    C = K // G
    keys = ("cos", "proj", "tt", "dd", "td")
    jk = np.array([[measures(z, np.r_[0:c * G, (c + 1) * G:K])[k] for k in keys] for c in range(C)])
    se = np.sqrt((C - 1) / C * ((jk - jk.mean(0)) ** 2).sum(0))
    # cosine is read only when both squared norms are above their noise floor (2 jackknife s.e.); else it can exceed 1
    ok = full["tt"] > 2 * se[2] and full["dd"] > 2 * se[3]
    return full | {k + "_se": float(e) for k, e in zip(keys, se)} | dict(K=K, above_floor=bool(ok))


def cluster_ci(vals, runs, rng, B=10000):
    u = sorted(set(runs))
    by = {r: [v for v, q in zip(vals, runs) if q == r] for r in u}
    bs = [np.mean(sum((by[r] for r in rng.choice(u, len(u))), [])) for _ in range(B)]
    return np.percentile(bs, [2.5, 97.5]).tolist()


def selfcheck(rng):
    gT, gD = rng.normal(size=(40, 7)) + 1.0, rng.normal(size=(40, 7)) - 0.5
    X = gT @ gD.T
    direct = (gT.sum(0) @ gD.sum(0) - (gT * gD).sum()) / (40 * 39)
    assert np.isclose(offdiag_mean(X, np.arange(40)), direct)


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    selfcheck(rng)
    out = {"per_actor": {}, "summary": {}}
    for n in (5, 10):
        for disc in ("gl", "gamma"):
            rows = []
            for f in sorted(glob.glob(f"results/gram_ip_team{n}_s*_c*_rep_{disc}.npz") + glob.glob(f"results/gram_ip_teamB{n}_s*_c*_rep_{disc}.npz")):
                tag = re.search(r"gram_ip_(.*)_rep_", f).group(1)
                a = actor(f)
                out["per_actor"][f"{tag}@{disc}"] = {k: float(v) for k, v in a.items()}
                rows.append((tag.rsplit("_c", 1)[0], a))
            if not rows:
                continue
            s = {"actors": len(rows), "below_floor": int(sum(not a["above_floor"] for _, a in rows)),
                 "td_pos": int(sum(a["td"] > 0 for _, a in rows)), "td_pos_2se": int(sum(a["td"] > 2 * a["td_se"] for _, a in rows)),
                 "td_neg_2se": int(sum(a["td"] < -2 * a["td_se"] for _, a in rows))}
            # pooled cosine over all actors (no selection on the noise floor): sums of unbiased terms, cluster bootstrap over training runs
            allruns = [r for r, _ in rows]
            pool = lambda rs: sum(a["td"] for r, a in rs) / np.sqrt(sum(a["tt"] for r, a in rs) * sum(a["dd"] for r, a in rs))
            u = sorted(set(allruns)); by = {r: [x for x in rows if x[0] == r] for r in u}
            s["cos_pooled"] = float(pool(rows))
            bs = [pool(sum((by[r] for r in rng.choice(u, len(u))), [])) for _ in range(10000)]
            s["cos_pooled_ci"] = np.nanpercentile(bs, [2.5, 97.5]).tolist()
            rows = [(r, a) for r, a in rows if a["above_floor"]]
            runs = [r for r, _ in rows]
            s["runs"] = len(set(runs))
            if not rows:
                out["summary"][f"{n}@{disc}"] = s
                print(f"{n:>2} units {disc:5s} pooled cos {s['cos_pooled']:+.3f} [{s['cos_pooled_ci'][0]:+.3f}, {s['cos_pooled_ci'][1]:+.3f}]  td>0 {s['td_pos']}/{s['actors']}, >2se {s['td_pos_2se']}, <-2se {s['td_neg_2se']} | above floor 0")
                continue
            for k in ("cos", "proj"):
                v = [a[k] for _, a in rows]
                s[k] = float(np.nanmean(v))
                s[k + "_ci"] = cluster_ci(v, runs, rng)
                s[k + "_min"], s[k + "_max"] = float(np.nanmin(v)), float(np.nanmax(v))
            out["summary"][f"{n}@{disc}"] = s
            print(f"{n:>2} units {disc:5s} pooled cos {s['cos_pooled']:+.3f} [{s['cos_pooled_ci'][0]:+.3f}, {s['cos_pooled_ci'][1]:+.3f}]"
                  f"  td>0 {s['td_pos']}/{s['actors']}, >2se {s['td_pos_2se']}, <-2se {s['td_neg_2se']} |"
                  f" above floor {len(rows):2d}  cos {s['cos']:+.3f} [{s['cos_ci'][0]:+.3f}, {s['cos_ci'][1]:+.3f}]"
                  f" (min {s['cos_min']:+.3f})  proj {s['proj']:+.3f} [{s['proj_ci'][0]:+.3f}, {s['proj_ci'][1]:+.3f}]")
    json.dump(out, open("results/gref_ip_summary.json", "w"), indent=1)
