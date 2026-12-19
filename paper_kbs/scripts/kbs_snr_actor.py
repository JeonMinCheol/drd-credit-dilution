"""Review R8."""
import collections
import csv
import os
import sys

import numpy as np

D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(D, "..", "paper", "scripts"))
from rev1127_dilution_rule import glm_log  # noqa: E402  (same fit as the paper's slope)

R = {(r["signal"], int(r["N"]), int(r["actor"]), r["checkpoint"], r["discount"]): (float(r["snr"]), float(r["snr_lo"]))
     for r in csv.DictReader(open(f"{D}/figdata/panel_a_snr_raw.csv"))}
NS, CKS, DISCS, SIGS = (5, 10, 20, 30), ("c1", "c2", "c3"), ("gamma", "gl"), ("team_gae", "lrd_gae")
assert len(R) == 192


def slope(sig, disc, drop=None, pick=None):
    y, X = [], []
    for ci, c in enumerate(CKS):
        for n in NS:
            for a in (pick[n] if pick else range(4)):
                if (n, a) == drop:
                    continue
                y.append(R[(sig, n, a, c, disc)][0])
                X.append([1.0 if j == ci else 0.0 for j in range(3)] + [np.log(n)])
    return glm_log(np.array(y), np.array(X))[-1]


for sig in SIGS:
    for disc in DISCS:
        b = slope(sig, disc)
        lo = [slope(sig, disc, (n, a)) for n in NS for a in range(4)]
        print(f"{sig:8s} {disc:5s} slope {b:+.2f}  leave-one-actor-out [{min(lo):+.2f}, {max(lo):+.2f}]")
        # cluster bootstrap over the 4 actors of each team size (Supplementary "Slope of the SNR"); a resample whose fit fails has no slope
        rng = np.random.default_rng(0)
        bs = []
        for _ in range(2000):
            try:
                bs.append(slope(sig, disc, pick={n: rng.integers(0, 4, 4) for n in NS}))
            except Exception:
                bs.append(np.nan)
        bs = np.array(bs)
        q = np.percentile(bs[np.isfinite(bs)], [2.5, 97.5])
        print(f"{'':14s} 95% cluster bootstrap [{q[0]:+.2f}, {q[1]:+.2f}], finite resamples {np.isfinite(bs).mean():.3f}")

body = []
for sig, name in (("team_gae", "Team GAE"), ("lrd_gae", "\\lrd{} GAE")):
    for i, n in enumerate(NS):
        for a in range(4):
            lead = f"\\multirow{{{5 * len(NS)}}}{{*}}{{{name}}}" if i == 0 and a == 0 else ""
            cells = []
            for disc in DISCS:
                for c in CKS:
                    s, l = R[(sig, n, a, c, disc)]
                    cells.append(f"${1e3 * s:.3f}" + ("^\\dagger$" if l <= 0 else "$"))
            body.append(f"    {lead} & {n} & {a + 1} & " + " & ".join(cells) + " \\\\")
        cells = []
        for disc in DISCS:
            for c in CKS:
                x = 1e3 * np.array([R[(sig, n, a, c, disc)][0] for a in range(4)])
                cells.append(f"${x.mean():.2f} \\pm {x.std(ddof=1):.2f}$")
        body.append(f"     & {n} & Mean & " + " & ".join(cells) + " \\\\")
        if i < len(NS) - 1:
            body.append("    \\cmidrule(lr){2-9}")
    if sig == "team_gae":
        body.append("    \\midrule")
# Section 6.3: DRD GAE above team GAE on average over the actors in every cell
assert all(np.mean([R[("lrd_gae", n, a, c, d)][0] for a in range(4)]) > np.mean([R[("team_gae", n, a, c, d)][0] for a in range(4)])
           for n in NS for c in CKS for d in DISCS)
res = collections.Counter((sig, R[k][1] > 0) for k in R for sig in [k[0]])
print("resolvable cells:", {s: res[(s, True)] for s in SIGS}, "of 96 each")
tex = ["\\begin{table}[!htbp]", "  \\centering",
       "  \\caption{SNR of the mean group gradient on the frozen team-reward actors ($\\times10^{-3}$, groups of 16 environments): every"
       " actor, and the mean $\\pm$ s.d. over the four actors of each team size. $^\\dagger$: the 95\\% chunk-bootstrap interval of"
       " $\\|\\E g\\|^2$ includes zero for this actor (\\cref{sec:diag}).}",
       "  \\label{tab:var}\\label{tab:app-snr-actor}", "  \\scriptsize\\renewcommand{\\arraystretch}{0.7}", "  \\setlength{\\tabcolsep}{4pt}",
       "  \\adjustbox{max width=\\linewidth}{\\begin{tabular}{lllcccccc}", "    \\toprule",
       "    & & & \\multicolumn{3}{c}{$\\gamma = 0.99$} & \\multicolumn{3}{c}{$\\gamma\\lambda \\approx 0.94$} \\\\",
       "    \\cmidrule(lr){4-6}\\cmidrule(lr){7-9}", "    Signal & $N$ & Actor & 5M & 7.5M & 10M & 5M & 7.5M & 10M \\\\", "    \\midrule"
       ] + body + ["    \\bottomrule", "  \\end{tabular}}", "\\end{table}"]
open(f"{D}/floats/tab_app_snr_actor.tex", "w").write("\n".join(tex) + "\n")
print("wrote floats/tab_app_snr_actor.tex")
