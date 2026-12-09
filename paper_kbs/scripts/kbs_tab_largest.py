"""Table of paired differences at the largest team of each benchmark for the KBS manuscript."""
import glob
import json
import os

import numpy as np
from scipy import stats

D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
S = os.path.join(D, "..", "runs", "smax", "results")
M = os.path.join(D, "..", "runs", "mpe", "results")


def per_seed(files):
    out = {}
    for f in files:
        if not os.path.exists(f):
            continue
        d = json.load(open(f))
        fin = d["final"] if isinstance(d["final"], list) else [d["final"]]
        sd = d["args"]["seeds"] if isinstance(d["args"]["seeds"], list) else [d["args"]["seeds"]]
        for s, v in zip(sd, fin):
            if v is not None:
                out[int(s)] = float(v)
    return out


def paired(a, b):
    ks = sorted(set(a) & set(b))
    x = np.array([a[k] - b[k] for k in ks])
    hw = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return x.mean(), x.std(ddof=1), int((x > 0).sum()), len(x)   # mean, s.d. over seeds


def g(p):
    return sorted(glob.glob(p))


sm8 = lambda pat: [f"{S}/{pat}_s{s}.json" for s in range(8)]  # noqa: E731
COLS = [  # (header, decimals, files per method)
    ("SMAX, 30 units", 3, dict(drd=sm8("fin_30u"), team=[f"{S}/q_team30_s{s}.json" for s in (0, 2, 4, 6)], stas=sm8("stas1_30u"),
                               gpae=sm8("q_gpae30"), lidr=sm8("q_lidru30"), dr=sm8("q_dru30"), prd=sm8("prds30"))),
    ("MPE spread, 32 agents", 3, dict(drd=g(f"{M}/fin_mpe32_s*.json"), team=g(f"{M}/spread32_team_s*.json"),
                                      stas=g(f"{M}/spread32_stas1_s*.json"), gpae=g(f"{M}/spread32_gpae_s*.json"),
                                      lidr=g(f"{M}/spread32_lidr_s*.json"), dr=g(f"{M}/spread32_dr_s*.json"),
                                      prd=g(f"{M}/spread32_prds_s*.json"))),
    ("LBF, 32 agents", 3, dict(drd=g(f"{M}/fin_lbf32_s*.json"), team=g(f"{M}/lbf32_team_s100*.json"), stas=g(f"{M}/lbf32_stas1_s*.json"),
                               gpae=g(f"{M}/lbf32_gpae_s100_s*.json"), lidr=g(f"{M}/lbf32_rev_base_lidr_bin_s*.json"),
                               dr=g(f"{M}/lbf32_rev_base_dr_bin_s*.json"), prd=g(f"{M}/lbf32_prds_s100*.json"))),
]
ROWS = [("Team reward", "team"), ("STAS", "stas"), ("GPAE", "gpae"), ("LIDR", "lidr"), ("Dr.Reinforce", "dr"), ("PRD-MAPPO-shared", "prd")]

cells, missing, all8 = {}, [], True
for head, dec, files in COLS:
    drd = per_seed(files["drd"])
    assert len(drd) == 8, (head, len(drd))
    for _, k in ROWS:
        other = per_seed(files[k])
        if not other:
            cells[head, k] = "--"
            missing.append(f"{head} {k}")
            continue
        m, sd, pos, n = paired(drd, other)
        assert n == 8, (head, k, n)
        all8 &= pos == n
        cells[head, k] = f"${m:+.{dec}f} \\pm {sd:.{dec}f}$"
        print(f"  {head:22s} DRD-{k:5s} {m:+.{dec}f} +- {sd:.{dec}f} ({pos}/{n})")

seeds = (" In every comparison \\lrd{} is ahead in all 8 seeds." if all8 else "")
if not all8:
    print("WARNING: not every comparison has DRD ahead in all 8 seeds; the caption no longer says so, give the seed counts instead")
lines = [
    "\\begin{table}[!htbp]",
    "  \\centering",
    "  \\caption{Lead of \\lrd{} over each method at the largest team of each benchmark, the setting of \\cref{fig:curves}. Each entry is",
    "  the final score of \\lrd{} minus that of the method, mean $\\pm$ s.d. over 8 seeds (win rate in SMAX, team return in MPE spread,",
    "  collection rate in LBF)." + seeds + "}",
    "  \\label{tab:largest}",
] + ([f"  % pending (re-run scripts/kbs_tab_largest.py when they arrive): {', '.join(missing)}"] if missing else []) + [
    "  \\footnotesize",
    "  \\adjustbox{max width=\\linewidth}{\\begin{tabular}{lccc}",
    "    \\toprule",
    "    Method & " + " & ".join(h for h, _, _ in COLS) + " \\\\",
    "    \\midrule",
] + [f"    {name} & " + " & ".join(cells[h, k] for h, _, _ in COLS) + " \\\\" for name, k in ROWS] + [
    "    \\bottomrule",
    "  \\end{tabular}}",
    "\\end{table}",
]
open(f"{D}/floats/tab_largest.tex", "w").write("\n".join(lines) + "\n")
print("wrote floats/tab_largest.tex" + (f"; pending: {', '.join(missing)}" if missing else ""))
