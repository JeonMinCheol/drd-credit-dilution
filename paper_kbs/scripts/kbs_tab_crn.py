"""Sources of the randomness after the step."""
import json
import os

import numpy as np

S = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "runs", "smax", "results")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "floats", "tab_app_crn.tex")
B = 2000
RET = {"team_gl": 1, "own_gl": 3}  # index of the return in V[..., j]


def path(n, s, c, ext):
    return f"{S}/crn_ckteam{n}_s{s}_c{c}.{ext}" if n != 30 else f"{S}/crn_ckteamB30_s{s}_s{s}_c{c}.{ext}"


def share(Vs, j):  # Vs: list of (states, F, 4, 4) -> (3,) source shares of the pooled after-step variance
    num = sum(V[:, :, :3, j].sum((0, 1)) for V in Vs)
    den = sum(V[:, :, 3, j].sum((0, 1)) for V in Vs)
    return num / den


rng = np.random.default_rng(0)
cell = {}  # (steps, n) -> row cells; computed in the original order so the bootstrap draws stay the same
for n in (5, 10, 20, 30):
    for c, steps in ((1, "5M"), (3, "10M")):
        if not all(os.path.exists(path(n, s, c, "npz")) for s in (0, 1)):
            print("missing", n, c)
            continue
        Vs = [np.load(path(n, s, c, "npz"))["V"] for s in (0, 1)]
        for s, V in zip((0, 1), Vs):  # each actor's share matches its JSON
            ref = json.load(open(path(n, s, c, "json")))
            for k, j in RET.items():
                assert np.allclose(share([V], j), ref[k]["share"], rtol=1e-5), (n, s, c, k)
        cells = []
        for k, j in RET.items():
            m = share(Vs, j)
            bt = np.stack([share([V[rng.integers(0, len(V), len(V))] for V in Vs], j) for _ in range(B)])
            lo, hi = np.percentile(bt, [2.5, 97.5], axis=0)
            cells += [f"{100 * m[x]:.0f} [{100 * lo[x]:.0f}, {100 * hi[x]:.0f}]" for x in range(3)]
        cell[steps, n] = " & ".join(cells)
        print(n, steps, cell[steps, n])
rows = []  # grouped by checkpoint: the step count once per block, then N
for steps in ("5M", "10M"):
    ns = [n for (st, n) in cell if st == steps]
    rows += [("" if i else steps) + f" & {n} & " + cell[steps, n] + r" \\" for i, n in enumerate(ns)]
    rows.append(r"\midrule")
rows.pop()

lines = [r"\begin{table}[t]", r"\centering\small",
         r"\caption{Sources of the randomness after the step (\cref{tab:diag}b, rest): share of $\mathrm{Var}[G\mid s,\mathbf a]$ that"
         r" remains when only one random stream varies and the other two are held fixed, in percent, for the return discounted by"
         r" $\gamma\lambda$ under the team reward and under the individual reward of \cref{sec:setting}. Two frozen team-reward actors"
         r" pooled at each team size and checkpoint, 256 states each, with 95\% bootstrap intervals over states. Shares are total"
         r" effects, so they can sum to more than 100\%.}",
         r"\label{tab:app-crn}", r"\setlength{\tabcolsep}{3pt}", r"\footnotesize",
         r"\adjustbox{max width=\linewidth}{\begin{tabular}{@{}lr ccc ccc@{}}", r"\toprule",
         r"& & \multicolumn{3}{c}{Team return} & \multicolumn{3}{c}{Individual return} \\",
         r"\cmidrule(lr){3-5}\cmidrule(l){6-8}",
         r"Steps & $N$ & Own later & Teammates' later & Environment & Own later & Teammates' later & Environment \\", r"\midrule",
         *rows, r"\bottomrule", r"\end{tabular}}", r"\end{table}", ""]
open(OUT, "w").write("\n".join(lines))
