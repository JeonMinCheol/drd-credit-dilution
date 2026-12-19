"""Sensitivity to when the decay of beta starts."""
import glob, json, os
import numpy as np
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
R = os.path.join(D, "..", "runs")
ENV = [("20u", "smax", "SMAX, 20 units", 3), ("27m", "smax", "27m\\_vs\\_30m", 3), ("lbf24", "mpe", "LBF, 24 agents", 3), ("mpe24", "mpe", "MPE spread, 24", 1)]
SCH = [("n", "none ($\\beta=1$)"), ("t0", "from the start"), ("t25", "from 25\\% (\\lrd{})"), ("t50", "from 50\\%"), ("t75", "from 75\\%"),
       ("r2t50", "from 50\\%, times $\\mathrm{clip}(R^2,0,1)$")]


def ps(fs):
    out = {}
    for f in fs:
        d = json.load(open(f)); fin = d["final"] if isinstance(d["final"], list) else [d["final"]]
        sd = d["args"]["seeds"] if isinstance(d["args"]["seeds"], list) else [d["args"]["seeds"]]
        for s, v in zip(sd, fin):
            out[int(s)] = float(v)
    return out


V = {(e, s): np.array(list(ps(glob.glob(f"{R}/{d}/results/tn_{e}_{s}_rep_s*.json")).values())) for e, d, _, _ in ENV for s, _ in SCH}
for k, v in V.items():
    assert len(v) == 4, (k, len(v))
best = {e: max((s for s, _ in SCH), key=lambda s: V[(e, s)].mean()) for e, _, _, _ in ENV}
body = []
for s, lab in SCH:
    cells = []
    for e, _, _, dec in ENV:
        m, sd = V[(e, s)].mean(), V[(e, s)].std(ddof=1)
        txt = f"{m:.{dec}f} \\pm {sd:.{dec}f}"
        cells.append(f"$\\mathbf{{{m:.{dec}f}}} \\pm {sd:.{dec}f}$" if best[e] == s else f"${txt}$")
    body.append(f"    {lab} & " + " & ".join(cells) + " \\\\")
open(f"{D}/floats/tab_sens.tex", "w").write("\n".join([
    "\\begin{table}[!htbp]", "  \\centering",
    "  \\caption{Sensitivity to when the decay of $\\beta$ starts, with the reward of \\cref{eq:lrd}, on seeds 8--11 (separate from those of",
    "  the other tables): mean $\\pm$ s.d. Bold marks the best schedule for each task.}",
    "  \\label{tab:sens}", "  \\footnotesize", "  \\setlength{\\tabcolsep}{4pt}",
    "  \\adjustbox{max width=\\linewidth}{\\begin{tabular}{lcccc}", "    \\toprule",
    "    Decay of $\\beta$ & " + " & ".join(l for _, _, l, _ in ENV) + " \\\\", "    \\midrule"] + body +
    ["    \\bottomrule", "  \\end{tabular}}", "\\end{table}"]) + "\n")
print("\n".join(body))
