"""LBF input controls."""
import glob
import json
import os

import numpy as np

D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
M = os.path.join(D, "..", "runs", "mpe", "results")
NS = (8, 16, 24, 32)


def ps(pat):
    out = {}
    for f in sorted(glob.glob(f"{M}/{pat}")):
        d = json.load(open(f))
        fin = d["final"] if isinstance(d["final"], list) else [d["final"]]
        sd = d["args"]["seeds"] if isinstance(d["args"]["seeds"], list) else [d["args"]["seeds"]]
        for s, v in zip(sd, fin):
            out[int(s)] = float(v)
    assert len(out) == 8, (pat, len(out))
    return out


def r2(pat):
    per = []
    for f in sorted(glob.glob(f"{M}/{pat}")):
        a = np.array(json.load(open(f))["metric"]["diag_rm_r2"], float)
        a = a.reshape(-1, a.shape[-1])
        a = a if a.shape[1] > a.shape[0] else a.T
        per += list(np.nanmean(a[:, -a.shape[1] // 4:], 1))
    assert len(per) == 8, (pat, len(per))
    return float(np.mean(per))


V = {n: dict(team=ps(f"lbf{n}_team_s100*.json"), drd=ps(f"fin_lbf{n}_s*.json"), raw=ps(f"fin_raw_lbf{n}_s*.json"),
             cf=ps(f"lbf{n}_teamcf_s100*.json")) for n in NS}
mean = lambda d: np.mean(list(d.values()))  # noqa: E731


def diff(a, b):
    x = np.array([a[s] - b[s] for s in range(8)])
    print(f"    {x.mean():+.3f} +- {x.std(ddof=1):.3f} ({(x > 0).sum()}/8)")
    return f"${x.mean():+.3f} \\pm {x.std(ddof=1):.3f}$"


body = [f"    Team reward & " + " & ".join(f"{mean(V[n]['team']):.3f}" for n in NS) + " \\\\",
        f"    \\lrd{{}}, relational input & " + " & ".join(f"{mean(V[n]['drd']):.3f}" for n in NS) + " \\\\",
        f"    \\lrd{{}}, absolute coordinates & " + " & ".join(f"{mean(V[n]['raw']):.3f}" for n in NS) + " \\\\",
        f"    Team reward, relational critic & " + " & ".join(f"{mean(V[n]['cf']):.3f}" for n in NS) + " \\\\", "    \\midrule",
        f"    \\lrd{{}}, absolute $-$ team & " + " & ".join(diff(V[n]['raw'], V[n]['team']) for n in NS) + " \\\\",
        f"    Relational critic $-$ team & " + " & ".join(diff(V[n]['cf'], V[n]['team']) for n in NS) + " \\\\", "    \\midrule",
        f"    $R^2$, relational input & " + " & ".join(f"{r2(f'fin_lbf{n}_s*.json'):.3f}" for n in NS) + " \\\\",
        f"    $R^2$, absolute coordinates & " + " & ".join(f"{r2(f'fin_raw_lbf{n}_s*.json'):.3f}" for n in NS) + " \\\\"]
open(f"{D}/floats/tab_app_lbfctrl.tex", "w").write("\n".join([
    "\\begin{table}[!htbp]", "  \\centering",
    "  \\caption{Input controls in LBF: collection rate (mean over 8 seeds), difference from the team reward (mean $\\pm$ s.d.) and the",
    "  $R^2$ of \\lrd{}'s reward model on each new batch before it is fitted to it. Absolute coordinates: \\lrd{} with the grid coordinates",
    "  in place of the relational input; relational critic: the team reward with the relational input added to the critic's input.}",
    "  \\label{tab:app-lbfctrl}", "  \\footnotesize", "  \\setlength{\\tabcolsep}{4pt}",
    "  \\adjustbox{max width=\\linewidth}{\\begin{tabular}{lcccc}", "    \\toprule",
    "    & $N=8$ & $N=16$ & $N=24$ & $N=32$ \\\\", "    \\midrule"] + body + ["    \\bottomrule", "  \\end{tabular}}", "\\end{table}"]) + "\n")
print("\n".join(body))
