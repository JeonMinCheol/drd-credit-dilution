"""PRD-MAPPO-shared in MPE spread next to the team reward and the no-op floor."""
import glob
import json
import os

import numpy as np

M = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "runs", "mpe")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "floats", "tab_app_prdmpe.tex")
noop = json.load(open(f"{M}/noop_spread.json"))


def load(pat):
    fin, e5, eT = [], [], []
    for f in sorted(glob.glob(f"{M}/results/{pat}")):
        d = json.load(open(f))
        for i, v in enumerate(d["final"]):
            e = np.asarray(d["metric"]["diag_ent"][i], float)
            fin.append(v), e5.append(e[len(e) // 20]), eT.append(e[-1])
    assert len(fin) == 8, (pat, len(fin))
    return np.mean(fin), np.mean(e5), np.mean(eT)


lines = [r"\begin{table}[!htbp]", r"\centering\small",
         r"\caption{PRD-MAPPO-shared in MPE spread: final score (mean over 8 seeds), policy entropy at 5\% of training and at its"
         r" end (the uniform policy has $\ln 5\approx1.61$), and the return of the policy that never moves (no-op, 1,000 episodes).}",
         r"\label{tab:app-prdmpe}", r"\setlength{\tabcolsep}{5pt}",
         r"\adjustbox{max width=\linewidth}{\begin{tabular}{@{}r ccc cc cc@{}}", r"\toprule",
         r"& \multicolumn{3}{c}{Final score} & \multicolumn{2}{c}{Entropy, team reward} & \multicolumn{2}{c}{Entropy, PRD-MAPPO-shared} \\",
         r"\cmidrule(lr){2-4}\cmidrule(lr){5-6}\cmidrule(l){7-8}",
         r"$N$ & No-op & Team reward & PRD-MAPPO-shared & 5\% & End & 5\% & End \\", r"\midrule"]
for n in (3, 6, 12, 24, 32):
    ft, t5, tT = load(f"tl_mpe{n}_team_s*.json")
    fp, p5, pT = load(f"spread{n}_prds_s*.json")
    lines.append(f"{n} & ${noop[str(n)]['mean']:.1f}$ & ${ft:.1f}$ & ${fp:.1f}$ & {t5:.2f} & {tT:.2f} & {p5:.2f} & {pT:.2f} \\\\")
    print(n, noop[str(n)]["mean"], round(ft, 1), round(fp, 1), round(t5, 2), round(tT, 2), round(p5, 2), round(pT, 2))
lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table}", ""]
open(OUT, "w").write("\n".join(lines))
