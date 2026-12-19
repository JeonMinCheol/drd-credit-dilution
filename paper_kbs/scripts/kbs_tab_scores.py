"""Supplementary tables of final scores."""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ns = {"__file__": os.path.join(HERE, "kbs_tab_main.py")}
src = open(ns["__file__"]).read()
exec(src[:src.index("def cell(")], ns)   # the loaders and COLS only
S, M, per_seed, g = ns["S"], ns["M"], ns["per_seed"], ns["g"]
F = os.path.join(HERE, "..", "floats")
BENCH = [("SMAX", "SMAX", (5, 10, 20, 30)), ("LBF", "LBF", (8, 16, 24, 32)),
         ("MPE", "MPE spread", (3, 6, 12, 24, 32))]
V = {(b, n): v for b, n, _, v in ns["COLS"]}
for n in (5, 10, 20, 30):   # individual reward (the simulator's damage), as kbs_fill_b1.dmg_files
    base = [f"{S}/q_oraref30_s{s}.json" for s in (0, 2)] if n == 30 else [f"{S}/q_oraref{n}_s0.json"]
    V["SMAX", n]["ind"] = per_seed(base + [f"{S}/rev_oraref{n}_s{s}.json" for s in range(4, 8)])
for n in (8, 16, 24, 32):
    V["LBF", n]["ind"] = per_seed(g(f"lbf{n}_oracle_s100*.json"))
for key, v in V.items():
    for k, x in v.items():
        assert sorted(x) == list(range(8)), (key, k, sorted(x))
NAMES = dict(ns["METHODS"][i][::-1] for i in range(len(ns["METHODS"])))
NAMES["ind"] = "Individual reward"
BASE = ["stas", "gpae", "lidr", "dr", "prd"]
DEC = {"SMAX": 3, "MPE": 3, "LBF": 3}   # three decimals in the supplement


def num(x, dec):
    return f"{x:.{dec}f}".replace("-", "$-$") if x < 0 else f"{x:.{dec}f}"


def msd(x, dec):
    x = np.array(list(x.values()))
    return f"${x.mean():.{dec}f} \\pm {x.std(ddof=1):.{dec}f}$"


def diff(a, b, dec):
    x = np.array([a[s] - b[s] for s in range(8)])
    return f"${x.mean():+.{dec}f} \\pm {x.std(ddof=1):.{dec}f}$"


def r2(n):   # last quarter of training, mean over runs and seeds (kbs_fill_b1 MPE panel)
    per = []
    for f in g(f"fin_mpe{n}_s*.json"):
        a = np.array(json.load(open(f))["metric"]["diag_rm_r2"], float)
        a = a.reshape(-1, a.shape[-1])
        a = a if a.shape[1] > a.shape[0] else a.T
        per += list(np.nanmean(a[:, -a.shape[1] // 4:], 1))
    assert len(per) == 8, (n, len(per))
    return float(np.mean(per))


def head(title, NS):
    return [f"    \\multicolumn{{2}}{{l}}{{{title}}} & " + " & ".join(str(n) for n in NS) + " \\\\", "    \\midrule"]


def row(group, name, cells):
    return f"    {group} & {name} & " + " & ".join(cells) + " \\\\"


sc, pd, ahead = [], [], []
for i, (b, title, NS) in enumerate(BENCH):
    dec = DEC[b]
    v = [V[b, n] for n in NS]
    keys = ["team", "drd"] + BASE + (["ind"] if "ind" in v[0] else [])
    sc.append((NS, head(title, NS)))   # one centred tabular per benchmark
    pd.append((NS, head(title, NS)))
    for j, k in enumerate(keys):
        name = NAMES[k] + (" (raw)" if (b, k) == ("LBF", "prd") else "")
        sc[-1][1].append(row("Score" if j == 0 else "", name, [msd(x[k], dec) for x in v]))
    if "ind" in v[0]:
        m = lambda d: np.mean(list(d.values()))  # noqa: E731
        rec = [100 * (m(x["drd"]) - m(x["team"])) / (m(x["ind"]) - m(x["team"])) for x in v]
        sc[-1][1].append(row("", "Recovered by \\lrd{}", [f"{r:.0f}\\%" for r in rec]))
    else:
        sc[-1][1].append(row("", "$R^2$ of \\lrd{}'s reward model", [f"{r2(n):.3f}" for n in NS]))
    for j, k in enumerate(["team"] + BASE):
        pd[-1][1].append(row("\\lrd{} $-$ method" if j == 0 else "", NAMES[k], [diff(x["drd"], x[k], dec) for x in v]))
    pd[-1][1].append("    \\cmidrule(lr){2-" + str(len(NS) + 2) + "}")
    for j, k in enumerate(BASE):
        pd[-1][1].append(row("Method $-$ team" if j == 0 else "", NAMES[k], [diff(x[k], x["team"], dec) for x in v]))
    ahead.append(all(V[b, NS[-1]]["drd"][s] > V[b, NS[-1]][k][s] for k in ["team"] + BASE for s in range(8)))
assert all(ahead), "the caption says DRD is ahead of every method in every seed at the largest team"


def table(caption, labels, blocks):
    out = ["\\begin{table}[!htbp]", "  \\centering", f"  \\caption{{{caption}}}", "  " + "".join(f"\\label{{{x}}}" for x in labels),
           "  \\footnotesize", "  \\setlength{\\tabcolsep}{4pt}"]
    out.append("  \\adjustbox{max width=\\linewidth}{\\begin{tabular}{@{}c@{}}")   # one scale for all blocks, each centred
    for i, (NS, body) in enumerate(blocks):
        out += ["  \\begin{tabular}{ll" + "c" * len(NS) + "}", "    \\toprule"] + body + \
               ["    \\bottomrule", "  \\end{tabular}" + (" \\\\ \\noalign{\\vskip 8pt}" if i < len(blocks) - 1 else "")]   # \\[8pt] is lost inside a row taller than the strut
    return "\n".join(out + ["  \\end{tabular}}", "\\end{table}"]) + "\n"


open(f"{F}/tab_app_scores.tex", "w").write(table(
    "Final scores, mean $\\pm$ s.d. over 8 seeds: win rate in SMAX, collection rate in LBF and team return in MPE spread. Recovered: "
    "fraction of the gap between the team reward and the individual reward that \\lrd{} closes. MPE spread has no individual reward, "
    "because its team reward is not a sum of per-agent terms. In LBF only the reward models read the relational input of \\cref{sec:obs}; "
    "PRD-MAPPO-shared has none and is marked raw (\\cref{app:baselines}).",
    ["tab:app-scores", "tab:smax", "tab:baselines", "tab:lbf"], sc))
open(f"{F}/tab_app_paired.tex", "w").write(table(
    "Paired differences in final score (\\cref{tab:app-scores}), mean $\\pm$ s.d. over 8 seeds. At the largest team of each benchmark "
    "\\lrd{} is ahead of every method in every seed.",
    ["tab:app-paired", "tab:app-baselines", "tab:mpe", "tab:largest"], pd))
print("\n".join(x for _, blk in sc + pd for x in blk))
print("wrote floats/tab_app_scores.tex and tab_app_paired.tex")
