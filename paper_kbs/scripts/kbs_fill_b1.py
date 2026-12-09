"""Fill the TBD cells left after the weight change with the new-beta DRD results."""
import glob
import json
import os
import re

import numpy as np

D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
S, M = os.path.join(D, "..", "runs", "smax", "results"), os.path.join(D, "..", "runs", "mpe", "results")
F = os.path.join(D, "floats")
T = "\\tbd"
SUM = {"spread6_team.json", "spread24_team.json"}  # these two hold the sum over agents


def ps(files, div=1.0):
    out = {}
    for f in files:
        if not os.path.exists(f):
            continue
        d = json.load(open(f))
        fin = d["final"] if isinstance(d["final"], list) else [d["final"]]
        sd = d["args"]["seeds"] if isinstance(d["args"]["seeds"], list) else [d["args"]["seeds"]]
        k = div if os.path.basename(f) in SUM else 1.0
        for s, v in zip(sd, fin):
            out[int(s)] = float(v) / k
    return out


s8 = lambda p: [f"{S}/{p}_s{s}.json" for s in range(8)]  # noqa: E731
mean = lambda d: float(np.mean(list(d.values())))  # noqa: E731


def full(d):
    return len(d) == 8


def pdiff(a, b, dec):
    if not (full(a) and full(b)):
        return T
    x = np.array([a[s] - b[s] for s in range(8)])
    return f"${x.mean():+.{dec}f} \\pm {x.std(ddof=1):.{dec}f}$"


def m3(d, dec=3):
    return (f"${mean(d):.{dec}f}$" if mean(d) < 0 else f"{mean(d):.{dec}f}") if full(d) else T


def lastq(files, key):
    per = []
    for f in files:
        a = np.array(json.load(open(f))["metric"][key], float)
        a = a.reshape(-1, a.shape[-1])
        a = a if a.shape[1] > a.shape[0] else a.T
        per += list(np.nanmean(a[:, -a.shape[1] // 4:], 1))
    assert len(per) == 8, (files[:1], len(per))
    return float(np.mean(per))


def team_files(n):
    return [f"{S}/q_team30_s{s}.json" for s in (0, 2, 4, 6)] if n == 30 else [f"{S}/scale_smacv2_{n}_units_1e7.json", f"{S}/q_team{n}_s4.json"]


def dmg_files(n):
    base = [f"{S}/q_oraref30_s{s}.json" for s in (0, 2)] if n == 30 else [f"{S}/q_oraref{n}_s0.json"]
    return base + [f"{S}/rev_oraref{n}_s{s}.json" for s in range(4, 8)]


def rows(s, pred, fn):
    out = []
    for l in s.split("\n"):
        if l.rstrip().endswith("\\\\") and "&" in l and pred(l):
            cells = [c.strip() for c in l.rstrip()[:-2].rstrip().split("&")]
            l = l[:len(l) - len(l.lstrip())] + " & ".join(fn(cells)) + " \\\\"
        out.append(l)
    return "\n".join(out)


TEAM = {n: ps(team_files(n)) for n in (5, 10, 20, 30)}
DRD = {n: ps(s8(f"fin_{n}u")) for n in (5, 10, 20, 30)}
assert all(full(v) for v in list(TEAM.values()) + list(DRD.values()))

# Table 5: maps with fixed unit types, written in full
MAPS = (("3m", "3m", "3m          "), ("8m", "8m", "8m          "), ("10m_vs_11m", "10m", "10m\\_vs\\_11m"), ("25m", "25m", "25m         "),
        ("27m_vs_30m", "27m", "27m\\_vs\\_30m"))
body = []
for mp, sh, lab in MAPS:
    t, d, nd = ps(s8(f"std_team_{mp}")), ps(s8(f"fin_{sh}")), ps(s8(f"fin_noann_{sh}"))
    body.append(f"    {lab} & {m3(t)} & {m3(d)} & {m3(nd)} & {pdiff(d, t, 3)} & {pdiff(d, nd, 3)} \\\\")
open(f"{F}/tab_std.tex", "w").write("\n".join([
    "\\begin{table}[!htbp]", "  \\centering",
    "  \\caption{Final win rate on the maps with fixed unit types, with differences as mean $\\pm$ s.d. over 8 seeds. Without decay:",
    "  $\\beta=1$ throughout training.}", "  \\label{tab:app-std}", "  \\small",
    "  \\adjustbox{max width=\\linewidth}{\\begin{tabular}{lccccc}", "    \\toprule",
    "    Map & Team & \\lrd & Without decay & \\lrd{} $-$ team & \\lrd{} $-$ without decay \\\\", "    \\midrule"] + body +
    ["    \\bottomrule", "  \\end{tabular}}", "\\end{table}"]) + "\n")
print("\n".join(body))

# Table 8: ablations at SMAX 20 units, LBF 24 and MPE spread 24 (variant - DRD), written in full (12-06: three benchmarks)
gm = lambda p: sorted(glob.glob(f"{M}/{p}"))  # noqa: E731
REF = {"smax": DRD[20], "lbf": ps(gm("fin_lbf24_s*.json")), "mpe": ps(gm("fin_mpe24_s*.json"))}
TEAMB = {"smax": TEAM[20], "lbf": ps(gm("lbf24_team_s100*.json")), "mpe": ps(gm("spread24_team*.json"), 24)}
NA = object()  # not run in this benchmark
ABL = [("Reference", "Team reward", TEAMB), ("", "\\lrd{}", REF),
       ("Share", "Own-action part only", {"smax": ps(s8("fin_abl_actc20")), "lbf": ps(gm("fin_abl_actc_lbf24_s*.json")), "mpe": ps(gm("fin_abl_actc_mpe24_s*.json"))}),
       ("", "State part only", {"smax": ps(s8("fin_abl_so20")), "lbf": ps(gm("fin_abl_so_lbf24_s*.json")), "mpe": ps(gm("fin_abl_so_mpe24_s*.json"))}),
       ("", "Own-action part + state shaping", {"smax": ps(s8("fin_abl_pb20")), "lbf": ps(gm("fin_abl_pb_lbf24_s*.json")), "mpe": ps(gm("fin_abl_pb_mpe24_s*.json"))}),
       ("Critic", "IPPO critic, team reward", {"smax": ps(s8("ippo_team_smacv2_20_units")), "lbf": ps(gm("ippo_team_lbf24_s*.json")), "mpe": ps(gm("ippo_team_mpe24_s*.json"))}),
       ("", "IPPO critic, \\lrd{}", {"smax": ps(s8("fin_abl_ippo20")), "lbf": ps(gm("fin_abl_ippo_lbf24_s*.json")), "mpe": ps(gm("fin_abl_ippo_mpe24_s*.json"))})]
DEC = {"smax": 1, "lbf": 1, "mpe": 1}   # 12-08: SMAX and LBF rates in %
SC = {"smax": 100.0, "lbf": 100.0, "mpe": 1.0}
pc = lambda d, b: {k: x * SC[b] for k, x in d.items()}  # noqa: E731
body, ahead = [], 0
for gi, (grp, lab, vals) in enumerate(ABL):
    if grp and gi:
        body.append("    \\midrule")
    cells = []
    for b in ("smax", "lbf", "mpe"):
        v = vals[b]
        if v is NA:
            cells += ["--", "--"]
        elif lab == "\\lrd{}":
            cells += [m3(pc(v, b), DEC[b]), f"${0:.{DEC[b]}f} \\pm {0:.{DEC[b]}f}$"]   # 12-08: 0 instead of --
        else:
            cells += [m3(pc(v, b), DEC[b]), pdiff(pc(v, b), pc(REF[b], b), DEC[b])]
            if full(v) and full(REF[b]) and lab != "Team reward":
                ahead += sum(v[k] > REF[b][k] for k in range(8))
    body.append(f"    {grp} & {lab} & " + " & ".join(cells) + " \\\\")
cap_ahead = " No variant is ahead of \\lrd{} in any seed." if ahead == 0 else ""
open(f"{F}/tab_ablation.tex", "w").write("\n".join([
    "\\begin{table*}[!htbp]", "  \\centering",
    "  \\caption{Ablations at 20 units in SMAX and with 24 agents in LBF and MPE spread: parts of the share and",
    "  the critic. Each pair of columns gives the score and its difference from \\lrd{} (mean $\\pm$ s.d. over 8 seeds); win rate",
    "  and collection rate in \\%." + cap_ahead + " Team reward: $\\beta=0$ in \\cref{eq:lrd}. State shaping: the state part paid as potential-based shaping. IPPO critic: a critic on each agent's",
    "  own observation.}",
    "  \\label{tab:ablation}\\label{tab:share-parts}\\label{tab:fixedbeta}", "  \\footnotesize", "  \\setlength{\\tabcolsep}{4pt}",
    "  \\adjustbox{max width=\\linewidth}{\\begin{tabular}{ll cc cc cc}", "    \\toprule",
    "    & & \\multicolumn{2}{c}{SMAX, 20 units} & \\multicolumn{2}{c}{LBF, 24 agents} & \\multicolumn{2}{c}{MPE spread, 24 agents} \\\\",
    "    \\cmidrule(lr){3-4}\\cmidrule(lr){5-6}\\cmidrule(lr){7-8}",
    "    & Variant & Score & $-$ \\lrd{} & Score & $-$ \\lrd{} & Score & $-$ \\lrd{} \\\\", "    \\midrule"] + body +
    ["    \\bottomrule", "  \\end{tabular}}", "\\end{table*}"]) + "\n")
print("\n".join(body)); print("ablation: variant-seeds ahead of DRD =", ahead)

# Table S3: DRD - method for the other credit methods in SMAX
PAT = {"STAS": "stas1_{n}u", "Dr.Reinforce": "q_dru{n}", "LIDR": "q_lidru{n}", "GPAE": "q_gpae{n}", "PRD-MAPPO-shared": "prds{n}"}
p = f"{F}/tab_app_baselines.tex"
cur = [None]


def fill_base(c):
    m = re.search(r"\\multirow\{\d+\}\{\*\}\{([^}(]+)", c[0])
    if m:
        cur[0] = m.group(1).strip()
    n = int(c[1])
    return c[:-1] + [pdiff(DRD[n], ps(s8(PAT[cur[0]].format(n=n))), 3)]


s = rows(open(p).read(), lambda l: "\\pm" in l or "\\tbd" in l, fill_base)
assert "\\tbd" not in s
open(p, "w").write(s)

# Table S4: SMAX final win rate, DRD rows
p = f"{F}/tab_smax_main.tex"
s = open(p).read()
s = rows(s, lambda l: l.lstrip().startswith("\\lrd{} &"), lambda c: [c[0]] + [m3(DRD[n]) for n in (5, 10, 20, 30)])
s = rows(s, lambda l: l.lstrip().startswith("\\lrd{} $-$ team"), lambda c: [c[0]] + [pdiff(DRD[n], TEAM[n], 3) for n in (5, 10, 20, 30)])
rec = {n: 100 * (mean(DRD[n]) - mean(TEAM[n])) / (mean(ps(dmg_files(n))) - mean(TEAM[n])) for n in (5, 10, 20, 30)}
s = rows(s, lambda l: l.lstrip().startswith("Recovered"), lambda c: [c[0]] + [f"{rec[n]:.0f}\\%" for n in (5, 10, 20, 30)])
assert "\\tbd" not in s
open(p, "w").write(s)
print("recovered:", {n: round(v) for n, v in rec.items()})

# Table S5: MPE spread
p = f"{F}/tab_mpe.tex"
s = open(p).read()


def fill_mpe(c):
    n = int(c[0])
    t, d = ps(sorted(glob.glob(f"{M}/spread{n}_team*.json")), n), ps(sorted(glob.glob(f"{M}/fin_mpe{n}_s*.json")))
    r2 = lastq(sorted(glob.glob(f"{M}/fin_mpe{n}_s*.json")), "diag_rm_r2")
    return [c[0], m3(t, 3), m3(d, 3), pdiff(d, t, 3), f"{r2:.3f}"]   # 12-08: three decimals in the supplement


s = rows(s, lambda l: re.match(r"\s*(3|6|12|24|32) &", l) is not None, fill_mpe)
assert "\\tbd" not in s
open(p, "w").write(s)

# Table S2: DRD reward-model R^2 and correlation with own damage (last quarter)
# seconds per update (fit + split) from the clean timing run on one GPU (12-02, runs/smax/rev_rm_cost_stas.py on the 64 server)
COST = json.load(open(f"{S}/rev_rm_cost_stas_64.json"))
p = f"{F}/tab_rmcost.tex"
s = open(p).read()
s = rows(s, lambda l: re.match(r"\s*(5|10|20|30) &", l) is not None,
         lambda c: [c[0], f"{lastq(s8('fin_' + c[0] + 'u'), 'diag_rm_r2'):.3f}", f"{lastq(s8('fin_' + c[0] + 'u'), 'diag_rm_corr'):.3f}", c[3],
                    f"{COST['smacv2_' + c[0] + '_units']['drd_total_s']:.3f}",
                    f"{lastq(s8('stas1_' + c[0] + 'u'), 'diag_rm_r2'):.3f}", f"{lastq(s8('stas1_' + c[0] + 'u'), 'diag_rm_corr'):.3f}", c[7],
                    f"{COST['smacv2_' + c[0] + '_units']['stas_total_s']:.3f}"])   # 12-08: three decimals in the supplement
assert "\\tbd" not in s
open(p, "w").write(s)
print("filled tab_std, tab_ablation, tab_app_baselines, tab_smax_main, tab_mpe, tab_rmcost")
