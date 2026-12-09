"""Table 6 of the KBS manuscript."""
import collections
import csv
import os

D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
g = collections.defaultdict(list)
for r in csv.DictReader(open(f"{D}/figdata/panel_a_snr_raw.csv")):
    g[(r["signal"], int(r["N"]), r["discount"], r["checkpoint"])].append((float(r["snr"]), float(r["snr_lo"])))
COLS = [(d, c) for d in ("gamma", "gl") for c in ("c1", "c2", "c3")]


def cell(v):
    assert len(v) == 4, len(v)
    x = [1e3 * s for s, _ in v]
    m = sum(x) / 4
    sd = (sum((a - m) ** 2 for a in x) / 3) ** 0.5   # standard deviation over the four actors
    k = sum(lo > 0 for _, lo in v)
    return f"${m:.2f} \\pm {sd:.2f}" + ("^{*}$" if k == 4 else "^\\dagger$" if k == 0 else "$")   # markers, not bold (bold means best elsewhere)


body, higher = [], True
for sig, name in (("team_gae", "Team GAE"), ("lrd_gae", "\\lrd{} GAE")):
    for i, N in enumerate((5, 10, 20)):
        lead = f"\\multirow{{3}}{{*}}{{{name}}}" if i == 0 else ""
        body.append(f"    {lead} & {N} & " + " & ".join(cell(g[(sig, N, d, c)]) for d, c in COLS) + " \\\\")
        if sig == "lrd_gae":
            higher &= all(sum(s for s, _ in g[("lrd_gae", N, d, c)]) > sum(s for s, _ in g[("team_gae", N, d, c)]) for d, c in COLS)
    if sig == "team_gae":
        body.append("    \\midrule")
assert higher, "DRD GAE is no longer above team GAE in every cell: the 6.3 sentence says it is"
tex = [
    "\\begin{table}[!htbp]",
    "  \\centering",
    "  \\caption{SNR of the mean group gradient on the frozen team-reward actors ($\\times10^{-3}$, groups of 16 environments),",
    "  mean $\\pm$ s.d. over the four actors. $^{*}$: the 95\\% interval of $\\|\\E g\\|^2$ excludes zero for all four actors (\\cref{sec:diag}); $^\\dagger$: for none of them; no mark: for some.}",
    "  \\label{tab:var}",
    "  \\footnotesize",
    "  \\setlength{\\tabcolsep}{4pt}",
    "  \\adjustbox{max width=\\linewidth}{\\begin{tabular}{llcccccc}",
    "    \\toprule",
    "    & & \\multicolumn{3}{c}{$\\gamma = 0.99$} & \\multicolumn{3}{c}{$\\gamma\\lambda \\approx 0.94$} \\\\",
    "    \\cmidrule(lr){3-5}\\cmidrule(lr){6-8}",
    "    Signal & $N$ & 5M & 7.5M & 10M & 5M & 7.5M & 10M \\\\",
    "    \\midrule",
] + body + ["    \\bottomrule", "  \\end{tabular}}", "\\end{table}"]
open(f"{D}/floats/tab_var.tex", "w").write("\n".join(tex) + "\n")
print("\n".join(body))
