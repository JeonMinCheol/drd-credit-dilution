"""Table 2(b) per actor, with 95% bootstrap intervals over states."""
import json
import os

import numpy as np

S = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "runs", "smax", "results")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "floats", "tab_app_diagci.tex")
B = 2000


def path(n, s, c, ext):
    return f"{S}/rev_mirage_q_ckteam{n}_s{s}_c{c}_e64.{ext}" if n != 30 else f"{S}/rev_mirage_q_ckteamB30_s{s}_s{s}_c{c}_e64.{ext}"


def comps(C, a):  # alive-weighted mean over states and agents -> (own, teammates, after-step)
    return (C * a[:, None]).sum((0, 2)) / a.sum()


def shares(v):
    return v[1] / v.sum(0), v[0] / v.sum(0)  # teammates' actions, own action


rng = np.random.default_rng(0)
rows = []
for n in (5, 10, 20, 30):
    for c, steps in ((1, "5M"), (3, "10M")):
        data, boot = [], []
        for s in (0, 1):
            z = np.load(path(n, s, c, "npz"))
            C, a = z["team_gl"], z["alive"]
            v = comps(C, a)
            ref = json.load(open(path(n, s, c, "json")))["team_gl"]
            assert np.allclose(v, [ref["v_own"], ref["v_oth"], ref["v_eps"]], rtol=1e-6), (n, s, c)
            idx = rng.integers(0, len(C), (B, len(C)))
            boot.append(np.stack([comps(C[i], a[i]) for i in idx]))  # (B, 3)
            data.append(v)
        per = [(shares(v), np.percentile(np.stack(shares(b.T)), [2.5, 97.5], axis=1)) for v, b in zip(data, boot)]
        pooled = shares(np.mean(data, 0)), np.percentile(np.stack(shares(np.mean(boot, 0).T)), [2.5, 97.5], axis=1)
        rows.append((n, steps, per, pooled))

pct = lambda x: f"{100 * x:.1f}"
cell = lambda m, ci, j: f"{pct(m[j])} [{pct(ci[0, j])}, {pct(ci[1, j])}]"
lines = [r"\begin{table}[t]", r"\centering\small",
         r"\caption{\Cref{tab:diag}b per actor: share of each agent's return variance explained by its teammates' current actions"
         r" and by its own action, in percent, for the two team-reward actors at each team size and the pooled value of"
         r" \cref{tab:diag}b, with 95\% bootstrap intervals over the 256 states of each actor.}",
         r"\label{tab:app-diagci}", r"\setlength{\tabcolsep}{4pt}",
         r"\adjustbox{max width=\linewidth}{\begin{tabular}{@{}lr ccc ccc@{}}", r"\toprule",
         r"& & \multicolumn{3}{c}{Teammates' actions} & \multicolumn{3}{c}{Own action} \\",
         r"\cmidrule(lr){3-5}\cmidrule(l){6-8}",
         r"Steps & $N$ & Actor 1 & Actor 2 & Pooled & Actor 1 & Actor 2 & Pooled \\", r"\midrule"]
for k, block in enumerate(("5M", "10M")):  # grouped by checkpoint: the step count once per block, then N
    if k:
        lines.append(r"\midrule")
    for i, (n, steps, per, (pm, pci)) in enumerate(r for r in rows if r[1] == block):
        lines.append(("" if i else steps) + f" & {n} & " + " & ".join([cell(*per[0], 0), cell(*per[1], 0), cell(pm, pci, 0),
                                                                        cell(*per[0], 1), cell(*per[1], 1), cell(pm, pci, 1)]) + r" \\")
lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table}", ""]
open(OUT, "w").write("\n".join(lines))
for n, steps, per, (pm, pci) in rows:
    print(n, steps, "pooled teammates", cell(pm, pci, 0), "own", cell(pm, pci, 1),
          "| actors", cell(*per[0], 0), cell(*per[1], 0), "|", cell(*per[0], 1), cell(*per[1], 1))
