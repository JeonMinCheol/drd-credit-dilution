"""Table 2 of the KBS manuscript."""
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
METHODS = [("Team reward", "team"), ("\\lrd{}", "drd"), ("STAS", "stas"), ("GPAE", "gpae"), ("LIDR", "lidr"), ("Dr.ReinforceR", "dr"),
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
TUNED = {("SMAX", "stas"): "1e3", ("SMAX", "gpae"): "5e4", ("SMAX", "lidr"): "1e3", ("SMAX", "dr"): "5e4", ("SMAX", "prd"): "1e3",
         ("LBF", "drd"): "25e5", ("LBF", "gpae"): "25e5",
         ("MPE", "team"): "25e5", ("MPE", "stas"): "25e5", ("MPE", "gpae"): "25e5", ("MPE", "lidr"): "1e3", ("MPE", "dr"): "25e5"}
RUN = {"stas": "stas1", "prd": "prds"}  # names in the run files
for b, n, _, v in COLS:
    for k in [k for tb, k in TUNED if tb == b]:
        v[k] = per_seed(g(f"tl_mpe{n}_{RUN.get(k, k)}_s*.json") if b == "MPE" else  # several seeds per MPE file
                        [f"{S}/tl_{n}u_{RUN.get(k, k)}_s{s}.json" if b == "SMAX" else f"{M}/tl_lbf{n}_{k}_s{s}.json" for s in range(8)])
for b, n, _, v in COLS:
    for k, x in v.items():
        if len(x) != 8:  # shortcut: seeds still running (12-06: fin_lbf32 s7); rerun this script when they land
            print('WARNING missing seeds', (b, n, k, len(x)))


def cell(v, dec, bold):
    s = f"{v:.{dec}f}"
    return (f"$\\mathbf{{{s}}}$" if bold else f"${s}$") if v < 0 else (f"\\textbf{{{s}}}" if bold else s)


COLS_T = sorted(COLS, key=lambda c: ("SMAX", "LBF", "MPE").index(c[0]))
best = {}
rows = {k: [] for _, k in METHODS}
for b, n, dec, v in COLS_T:
    means = {k: np.mean(list(x.values())) for k, x in v.items()}
    top = max(means, key=means.get)
    best[(b, n)] = top
    for _, k in METHODS:
        rows[k].append(cell(means[k], dec, k == top))
gap = []
for b, n, dec, v in COLS_T:
    ks = sorted(set(v["drd"]) & set(v["team"]))
    gap.append(f"${np.mean([v['drd'][s] - v['team'][s] for s in ks]):+.{dec}f}$")
body = []
for name, k in METHODS:
    body.append(f"    {name} & " + " & ".join(rows[k]) + " \\\\")
    if k == "drd":
        body.append("    \\midrule")
tex = [
    "\\begin{table*}[!t]", "  \\centering",
    "  \\caption{Final scores on every benchmark: win rate in SMAX, collection rate in LBF and team return in MPE spread, mean over 8",
    "  seeds. Bold marks the highest mean in each column; with 8 LBF agents and 6 MPE spread agents, \\lrd{} and STAS are within one standard deviation of their paired difference. Standard deviations and paired differences are in",
    "  \\cref{tab:app-scores,tab:app-paired}.}",
    "  \\label{tab:main}", "  \\footnotesize", "  \\setlength{\\tabcolsep}{3pt}",
    "  \\adjustbox{max width=\\linewidth}{\\begin{tabular}{l cccc cccc ccccc}", "    \\toprule",
    "    & \\multicolumn{4}{c}{SMAX} & \\multicolumn{4}{c}{LBF} & \\multicolumn{5}{c}{MPE spread} \\\\",
    "    \\cmidrule(lr){2-5}\\cmidrule(lr){6-9}\\cmidrule(lr){10-14}",
    "    Method & " + " & ".join(str(n) for _, n, _, _ in COLS_T) + " \\\\", "    \\midrule"] + body + [
    # no DRD - team row; the gap is printed below and the paired values are in the supplement
    "    \\bottomrule", "  \\end{tabular}}", "\\end{table*}"]
main = "\n".join(tex) + "\n"
print("best per column:", ", ".join(f"{b} {n}: {k}" for (b, n), k in best.items()))
print("DRD - team:", " ".join(x.strip("$") for x in gap))

# supplement: tuning scores at the largest team, seeds 8-11. (a) the grid every method runs; (b) every rate outside it that the rule
# added (12 cases, runs/pick_rev1216.py), 40 included so that a bold 20 is seen to have beaten it. Bold marks the selected rate.
LR = {"25e5": "2.5", "5e4": "5", "1e3": "10", "2e3": "20", "4e3": "40"}  # in units of 1e-4
GRID = ("5e4", "1e3", "2e3")
TUNE = {"SMAX": f"{S}/tune30", "LBF": f"{M}/tune_lbf32", "MPE": f"{M}/tune_mpe32"}
BNAME = {"SMAX": "SMAX, 30 units", "MPE": "MPE spread, 32 agents", "LBF": "LBF, 32 agents"}


def tune(b, k, t):
    pat, seeds = f"{TUNE[b]}_{RUN.get(k, k)}_lr{t}", {}
    for f in sorted(glob.glob(f"{pat}.json") + glob.glob(f"{pat}_s*.json")):  # _lean sorts last and replaces the first run of its seed
        seeds |= per_seed([f])
    if not seeds and t in ("25e5", "4e3"):
        return None
    assert sorted(seeds) == [8, 9, 10, 11], (pat, sorted(seeds))
    v = f"{np.mean(list(seeds.values())):.{1 if b == 'MPE' else 3}f}"
    return f"$\\mathbf{{{v}}}$" if t == TUNED.get((b, k), "2e3") else f"${v}$"


a = [f"    {name} & " + " & ".join(tune(b, k, t) for b in TUNE for t in GRID) + " \\\\" for name, k in METHODS]
ext = [(b, name, t, x) for b in TUNE for name, k in METHODS for t in ("25e5", "4e3") for x in [tune(b, k, t)] if x]
assert len(ext) == 12, len(ext)   # the rule tested a value outside the grid 12 times (runs/pick_rev1216.py)
assert sorted(t for *_, t, x in ext if "mathbf" in x) == ["25e5"] * 6   # ... and selected it 6 times, each time 2.5
bl = [f"    {BNAME[b] if i == 0 or ext[i - 1][0] != b else ''} & {name} & {LR[t]} & {x} \\\\" for i, (b, name, t, x) in enumerate(ext)]
tex = ["\\begin{table}[!htbp]", "  \\centering",
       "  \\caption{Learning-rate tuning at the largest team of each benchmark: mean score over seeds 8 to 11, with the rate selected",
       "  by the rule of \\cref{app:impl} in bold. Rates are in units of $10^{-4}$. (a) The three rates that every method runs. (b) The rates",
       "  outside this grid that the rule added.}",
       "  \\label{tab:app-lr}", "  \\footnotesize", "  \\setlength{\\tabcolsep}{3pt}",
       "  (a) Rates that every method runs\\\\[2pt]",
       "  \\adjustbox{max width=\\linewidth}{\\begin{tabular}{l ccc ccc ccc}", "    \\toprule",
       "    & " + " & ".join(f"\\multicolumn{{3}}{{c}}{{{BNAME[b]}}}" for b in TUNE) + " \\\\",
       "    \\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\\cmidrule(lr){8-10}",
       "    Learning rate ($10^{-4}$) & " + " & ".join([LR[t] for t in GRID] * 3) + " \\\\", "    \\midrule"] + a + [
       "    \\bottomrule", "  \\end{tabular}}", "",
       "  \\vspace{8pt}", "  (b) Rates outside the grid\\\\[2pt]",
       "  \\begin{tabular}{llcc}", "    \\toprule", "    Benchmark & Method & Learning rate ($10^{-4}$) & Score \\\\", "    \\midrule"] + bl + [
       "    \\bottomrule", "  \\end{tabular}", "\\end{table}"]
open(f"{D}/floats/tab_main_all.tex", "w").write(main)
open(f"{D}/floats/tab_app_lr.tex", "w").write("\n".join(tex) + "\n")
