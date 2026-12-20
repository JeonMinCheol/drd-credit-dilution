"""Table S15."""
import json
import os

import numpy as np

D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
S = os.path.join(D, "..", "runs", "smax", "results")
KEYS = [("own", lambda r: r["lrd"]["var_share_util"]), ("lrd", lambda r: r["cf"]["lrd"]["corr"]),
        ("lidr", lambda r: r["cf"]["lidr"]["corr"]), ("ind", lambda r: r["cf"]["oracle_split"]["corr"])]
rows, npairs = [], set()
for n in (5, 10, 20):
    fs = [f"{S}/rev_ident_team{n}.json"] + [f"{S}/rev_ident_team{n}_p{a}{a + 1}.json" for a in (2, 4, 6)]
    R = [json.load(open(f)) for f in fs if os.path.exists(f)]
    npairs.add(len(R))
    vals = {k: np.array([g(r) for r in R]) for k, g in KEYS}
    cell = lambda x, d=3: f"${x.mean():.{d}f} \\pm {x.std(ddof=1):.{d}f}$" if len(x) > 1 else f"{x[0]:.{d}f}"  # noqa: E731
    # three decimals for the own-action share, whose spread over pairs is below 0.005

    rep = [f"{S}/rev_ident_team{n}_p{a}{a + 1}_rep.json" for a in (0, 2, 4, 6)]
    own = cell(np.array([json.load(open(f))["lrd"]["var_share_util_rep"] for f in rep]), 3) if all(map(os.path.exists, rep)) else "\\tbd"
    rows.append(f"    {n} units & {own} & " + " & ".join(cell(vals[k]) for k, _ in KEYS if k != "own") + " \\\\")
    print(n, len(R), {k: np.round(v, 3).tolist() for k, v in vals.items()})
assert len(npairs) == 1, f"unequal numbers of pairs per size: {npairs}"
k = npairs.pop()
if k < 4:
    print(f"WARNING: only {k} pair(s) per size so far; rerun when runs/smax/results/rev_ident_s8_chain.log says 'all done'")
tex = ["\\begin{table}[!htbp]", "  \\centering",
       "  \\caption{Own-action part of the \\lrd{} split in SMAX, on team-reward actors: its share of the variance of the relabeled"
       " reward at $\\beta=1$, $Nd_i$, and the correlation of each method's own-action term with the simulator's own-action effect $c_i$. Mean $\\pm$ s.d. over"
       f" {k} pairs of actors.}}",
       "  \\label{tab:app-ident}", "  \\small", "  \\adjustbox{max width=\\linewidth}{\\begin{tabular}{lcccc}", "    \\toprule",
       "    & own-action share & \\multicolumn{3}{c}{correlation with $c_i$} \\\\", "    \\cmidrule(lr){3-5}",
       "    Team size & of $\\mathrm{Var}(Nd_i)$ & \\lrd{} & LIDR & individual reward \\\\", "    \\midrule"] + rows + [
       "    \\bottomrule", "  \\end{tabular}}", "\\end{table}"]
if k == 4:
    open(f"{D}/floats/tab_app_ident.tex", "w").write("\n".join(tex) + "\n")
    print("wrote floats/tab_app_ident.tex")
