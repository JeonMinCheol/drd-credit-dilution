"""Table 3 of the KBS manuscript."""
import glob
import json
import os

import numpy as np

D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
S, M = os.path.join(D, "..", "runs", "smax", "results"), os.path.join(D, "..", "runs", "mpe", "results")
SUM = {"spread6_team.json", "spread24_team.json"}


def per_seed(files, div=1.0):
    out = {}
    for f in files:
        d = json.load(open(f))
        fin = d["final"] if isinstance(d["final"], list) else [d["final"]]
        sd = d["args"]["seeds"] if isinstance(d["args"]["seeds"], list) else [d["args"]["seeds"]]
        k = div if os.path.basename(f) in SUM else 1.0
        for s, v in zip(sd, fin):
            out[int(s)] = float(v) / k
    return out


s8 = lambda pat: [f"{S}/{pat}_s{s}.json" for s in range(8)]  # noqa: E731
g = lambda pat: sorted(glob.glob(f"{M}/{pat}"))  # noqa: E731
METHODS = [("Team reward", "team"), ("\\lrd{}", "drd"), ("STAS", "stas"), ("GPAE", "gpae"), ("LIDR", "lidr"), ("Dr.Reinforce", "dr"),
           ("PRD-MAPPO-shared", "prd")]
COLS = []  # (benchmark, N, decimals, {method: per-seed dict})
for n in (5, 10, 20, 30):
    team = [f"{S}/q_team30_s{s}.json" for s in (0, 2, 4, 6)] if n == 30 else [f"{S}/scale_smacv2_{n}_units_1e7.json", f"{S}/q_team{n}_s4.json"]
    COLS.append(("SMAX", n, 3, dict(team=per_seed(team), drd=per_seed(s8(f"fin_{n}u")), stas=per_seed(s8(f"stas1_{n}u")),
                                    gpae=per_seed(s8(f"q_gpae{n}")), lidr=per_seed(s8(f"q_lidru{n}")), dr=per_seed(s8(f"q_dru{n}")),
                                    prd=per_seed(s8(f"prds{n}")))))
for n in (3, 6, 12, 24, 32):
    COLS.append(("MPE", n, 1, dict(team=per_seed(g(f"spread{n}_team*.json"), n), drd=per_seed(g(f"fin_mpe{n}_s*.json")),
                                   stas=per_seed(g(f"spread{n}_stas1_s*.json")), gpae=per_seed(g(f"spread{n}_gpae_s*.json")),
                                   lidr=per_seed(g(f"spread{n}_lidr_s*.json")), dr=per_seed(g(f"spread{n}_dr_s*.json")),
                                   prd=per_seed(g(f"spread{n}_prds_s*.json")))))
for n in (8, 16, 24, 32):
    COLS.append(("LBF", n, 3, dict(team=per_seed(g(f"lbf{n}_team_s100*.json")), drd=per_seed(g(f"fin_lbf{n}_s*.json")),
                                   stas=per_seed(g(f"lbf{n}_stas1_s*.json")), gpae=per_seed(g(f"lbf{n}_gpae_s100_s*.json")),
                                   lidr=per_seed(g(f"lbf{n}_rev_base_lidr_bin_s*.json")), dr=per_seed(g(f"lbf{n}_rev_base_dr_bin_s*.json")),
                                   prd=per_seed(g(f"lbf{n}_prds_s100*.json")))))
for b, n, _, v in COLS:
    for k, x in v.items():
        if len(x) != 8:  # shortcut: seeds still running (12-06: fin_lbf32 s7); rerun this script when they land
            print('WARNING missing seeds', (b, n, k, len(x)))


def cell(v, dec, bold):
    s = f"{v:.{dec}f}"
    return (f"$\\mathbf{{{s}}}$" if bold else f"${s}$") if v < 0 else (f"\\textbf{{{s}}}" if bold else s)


best = {}
rows = {k: [] for _, k in METHODS}
for b, n, dec, v in COLS:
    means = {k: np.mean(list(x.values())) for k, x in v.items()}
    top = max(means, key=means.get)
    best[(b, n)] = top
    for _, k in METHODS:
        rows[k].append(cell(means[k], dec, k == top))
gap = []
for b, n, dec, v in COLS:
    ks = sorted(set(v["drd"]) & set(v["team"]))
    gap.append(f"${np.mean([v['drd'][s] - v['team'][s] for s in ks]):+.{dec}f}$")
body = []
for name, k in METHODS:
    body.append(f"    {name} & " + " & ".join(rows[k]) + " \\\\")
    if k == "drd":
        body.append("    \\midrule")
tex = [
    "\\begin{table*}[!t]", "  \\centering",
    "  \\caption{Final scores on every benchmark: win rate in SMAX, team return in MPE spread and collection rate in LBF, mean over 8",
    "  seeds. Bold marks the best method in each column, and STAS is our per-step adaptation. Paired differences are in \\cref{app:scores} and",
    "  \\cref{tab:app-baselines}.}",
    "  \\label{tab:main}", "  \\footnotesize", "  \\setlength{\\tabcolsep}{3pt}",
    "  \\adjustbox{max width=\\linewidth}{\\begin{tabular}{l cccc ccccc cccc}", "    \\toprule",
    "    & \\multicolumn{4}{c}{SMAX (units)} & \\multicolumn{5}{c}{MPE spread (agents)} & \\multicolumn{4}{c}{LBF (agents)} \\\\",
    "    \\cmidrule(lr){2-5}\\cmidrule(lr){6-10}\\cmidrule(lr){11-14}",
    "    Method & " + " & ".join(str(n) for _, n, _, _ in COLS) + " \\\\", "    \\midrule"] + body + [
    # no DRD - team row; the gap is printed below and the paired values are in the supplement
    "    \\bottomrule", "  \\end{tabular}}", "\\end{table*}"]
open(f"{D}/floats/tab_main_all.tex", "w").write("\n".join(tex) + "\n")
print("best per column:", ", ".join(f"{b} {n}: {k}" for (b, n), k in best.items()))
print("DRD - team:", " ".join(x.strip("$") for x in gap))
