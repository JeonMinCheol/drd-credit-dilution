"""Full measurement with the final setting (t25 + rep: --rm-beta 1 --rm-tfrac 0.25 --rm-replace, seeds 0-7, runs fin_*) against the
team reward, the manuscript's DRD (t50 + mp, b1ann05_*) and the individual reward. Paired by seed, mean +- s.d. (ddof 1) and the
number of seeds ahead. Prints what is missing. Run: python paper_kbs/scripts/kbs_fin_summary.py"""
import glob, json, os
import numpy as np
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "runs")
S, M = f"{R}/smax/results", f"{R}/mpe/results"
SUM = {"spread6_team.json", "spread24_team.json"}


def ps(files, div=1.0):
    out = {}
    for f in files:
        if not os.path.exists(f):
            continue
        d = json.load(open(f)); fin = d["final"] if isinstance(d["final"], list) else [d["final"]]
        sd = d["args"]["seeds"] if isinstance(d["args"]["seeds"], list) else [d["args"]["seeds"]]
        k = div if os.path.basename(f) in SUM else 1.0
        for s, v in zip(sd, fin):
            if v is not None:
                out[int(s)] = float(v) / k
    return out


s8 = lambda p, d=S: [f"{d}/{p}_s{s}.json" for s in range(8)]  # noqa: E731
g = lambda p: sorted(glob.glob(f"{M}/{p}"))  # noqa: E731
mean = lambda v: np.mean(list(v.values())) if v else float("nan")  # noqa: E731


def pd(a, b, dec):
    k = sorted(set(a) & set(b))
    if len(k) < 2:
        return f"(n={len(k)})".ljust(22)
    x = np.array([a[s] - b[s] for s in k])
    return f"{x.mean():+.{dec}f} ± {x.std(ddof=1):.{dec}f} [{(x > 0).sum()}/{len(x)}]".ljust(22)


def team_smax(n):
    return [f"{S}/q_team30_s{s}.json" for s in (0, 2, 4, 6)] if n == 30 else [f"{S}/scale_smacv2_{n}_units_1e7.json", f"{S}/q_team{n}_s4.json"]


def dmg(n):
    base = [f"{S}/q_oraref30_s{s}.json" for s in (0, 2)] if n == 30 else [f"{S}/q_oraref{n}_s0.json"]
    return base + [f"{S}/rev_oraref{n}_s{s}.json" for s in range(4, 8)]


rows = []
for n in (5, 10, 20, 30):
    rows.append((f"SMAX {n}u", 3, ps(s8(f"fin_{n}u")), ps(team_smax(n)), ps(s8(f"b1ann05_{n}u")), ps(dmg(n))))
for mp, sh in (("3m", "3m"), ("8m", "8m"), ("10m_vs_11m", "10m"), ("25m", "25m"), ("27m_vs_30m", "27m")):
    rows.append((sh, 3, ps(s8(f"fin_{sh}")), ps(s8(f"std_team_{mp}")), ps(s8(f"b1ann05_{sh}")), {}))
for n in (3, 6, 12, 24, 32):
    rows.append((f"MPE {n}", 2, ps(g(f"fin_mpe{n}_s*.json")), ps(g(f"spread{n}_team*.json"), n), ps(g(f"mpe{n}_b1ann05_s*.json")), {}))
for n in (8, 16, 24, 32):
    rows.append((f"LBF {n}", 3, ps(g(f"fin_lbf{n}_s*.json")), ps(g(f"lbf{n}_team_s100*.json")), ps(g(f"lbf{n}_b1ann05_s*.json")),
                 ps(g(f"lbf{n}_oracle_s100*.json"))))
print(f"{'setting':10s} {'n':>2s} {'final':>9s} {'team':>9s} {'old DRD':>9s} | {'final - team':22s} {'final - old DRD':22s} recovered(final/old)")
for lab, dec, f, t, o, ind in rows:
    rec = ""
    if ind and f and t:
        rec = f"{100 * (mean(f) - mean(t)) / (mean(ind) - mean(t)):.0f}% / {100 * (mean(o) - mean(t)) / (mean(ind) - mean(t)):.0f}%"
    print(f"{lab:10s} {len(f):2d} {mean(f):9.{dec}f} {mean(t):9.{dec}f} {mean(o):9.{dec}f} | {pd(f, t, dec)} {pd(f, o, dec)} {rec}")
print("\nablations (variant - final DRD of the same setting)")
for lab, v, ref, dec in (("20u own-action (actc)", ps(s8("fin_abl_actc20")), ps(s8("fin_20u")), 3),
                         ("20u state part (so)", ps(s8("fin_abl_so20")), ps(s8("fin_20u")), 3),
                         ("20u PB", ps(s8("fin_abl_pb20")), ps(s8("fin_20u")), 3),
                         ("20u IPPO critic", ps(s8("fin_abl_ippo20")), ps(s8("fin_20u")), 3),
                         ("LBF24 actc", ps(g("fin_abl_actc_lbf24_s*.json")), ps(g("fin_lbf24_s*.json")), 3),
                         ("LBF24 so", ps(g("fin_abl_so_lbf24_s*.json")), ps(g("fin_lbf24_s*.json")), 3),
                         ("LBF24 PB", ps(g("fin_abl_pb_lbf24_s*.json")), ps(g("fin_lbf24_s*.json")), 3),
                         ("MPE24 actc", ps(g("fin_abl_actc_mpe24_s*.json")), ps(g("fin_mpe24_s*.json")), 2),
                         ("MPE24 so", ps(g("fin_abl_so_mpe24_s*.json")), ps(g("fin_mpe24_s*.json")), 2),
                         ("MPE24 PB", ps(g("fin_abl_pb_mpe24_s*.json")), ps(g("fin_mpe24_s*.json")), 2)):
    print(f"  {lab:22s} n={len(v)} mean {mean(v):.{dec}f} | {pd(v, ref, dec)}")
