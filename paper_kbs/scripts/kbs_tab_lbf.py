"""Supplementary LBF table."""
import glob
import json
import os

import numpy as np

D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
M = os.path.join(D, "..", "runs", "mpe", "results")
NS = (8, 16, 24, 32)


def per_seed(files):
    out = {}
    for f in files:
        d = json.load(open(f))
        fin = d["final"] if isinstance(d["final"], list) else [d["final"]]
        sd = d["args"]["seeds"] if isinstance(d["args"]["seeds"], list) else [d["args"]["seeds"]]
        for s, v in zip(sd, fin):
            out[int(s)] = float(v)
    return out


PAT = dict(team="lbf{n}_team_s100*.json", drd="fin_lbf{n}_s*.json", stas="lbf{n}_stas1_s*.json", gpae="lbf{n}_gpae_s100_s*.json",
           lidr="lbf{n}_rev_base_lidr_bin_s*.json", dr="lbf{n}_rev_base_dr_bin_s*.json", prd="lbf{n}_prds_s100*.json",
           ind="lbf{n}_oracle_s100*.json")
V = {(k, n): per_seed(sorted(glob.glob(f"{M}/{p.format(n=n)}"))) for k, p in PAT.items() for n in NS}
for key, v in V.items():
    if len(v) != 8:  # shortcut: seeds still running (12-06: fin_lbf32 s7); rerun this script when they land
        print('WARNING missing seeds', (key, len(v)))
mean = {key: np.mean(list(v.values())) for key, v in V.items()}


def rec(k, n):
    r = 100 * (mean[k, n] - mean["team", n]) / (mean["ind", n] - mean["team", n])
    return f"${r:.0f}$\\%" if r < 0 else f"{r:.0f}\\%"


def diff(a, b, n):
    ks = sorted(set(V[a, n]) & set(V[b, n]))
    x = np.array([V[a, n][s] - V[b, n][s] for s in ks])
    return f"\\multicolumn{{2}}{{c}}{{${x.mean():+.3f} \\pm {x.std(ddof=1):.3f}$}}"


ROWS = [("Team reward", "team"), ("\\lrd", "drd"), ("STAS", "stas"), ("GPAE", "gpae"), ("LIDR", "lidr"), ("Dr.Reinforce", "dr"),
        ("PRD-MAPPO-shared (raw)", "prd"), ("Individual reward", "ind")]
body = [f"    {name} & " + " & ".join(f"{mean[k, n]:.3f} & {rec(k, n)}" for n in NS) + " \\\\" for name, k in ROWS]
tex = [
    "\\begin{table}[!htbp]", "  \\centering",
    "  \\caption{Level-Based Foraging: collection rate and recovered fraction of the gap to the individual reward. Only the reward models"
    " read the relational input of \\cref{sec:obs}; PRD-MAPPO-shared has none and is marked raw. STAS: our per-step adaptation; the"
    " other baselines: our MAPPO implementations (\\cref{app:baselines}).}",
    "  \\label{tab:lbf}", "  \\footnotesize", "  \\setlength{\\tabcolsep}{4pt}",
    "  \\adjustbox{max width=\\linewidth}{\\begin{tabular}{l" + "cc" * len(NS) + "}", "    \\toprule",
    "    & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{$N={n}$}}" for n in NS) + " \\\\",
    "    " + "".join(f"\\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}" for i in range(len(NS))),
    "    Method & " + " & ".join("rate & rec." for _ in NS) + " \\\\", "    \\midrule"] + body + [
    "    \\midrule",
    "    \\lrd{} $-$ team & " + " & ".join(diff("drd", "team", n) for n in NS) + " \\\\",
    "    \\lrd{} $-$ STAS & " + " & ".join(diff("drd", "stas", n) for n in NS) + " \\\\",
    "    \\bottomrule", "  \\end{tabular}}", "\\end{table}"]
open(f"{D}/floats/tab_lbf.tex", "w").write("\n".join(tex) + "\n")
print("\n".join(body[:2]))
print("wrote floats/tab_lbf.tex")
