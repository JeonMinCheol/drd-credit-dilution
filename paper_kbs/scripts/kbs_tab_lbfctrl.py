"""LBF controls."""
import glob
import json
import os

import numpy as np
from tuned import swap  # 12-18: runs at the tuned learning rates

D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
M = os.path.join(D, "..", "runs", "mpe", "results")
NS = (8, 16, 24, 32)


def ps(pat):
    out = {}
    for f in swap(sorted(glob.glob(f"{M}/{pat}"))):
        d = json.load(open(f))
        fin = d["final"] if isinstance(d["final"], list) else [d["final"]]
        sd = d["args"]["seeds"] if isinstance(d["args"]["seeds"], list) else [d["args"]["seeds"]]
        for s, v in zip(sd, fin):
            out[int(s)] = float(v)
    assert len(out) == 8, (pat, len(out))
    return out


def r2(pat):
    per = []
    for f in swap(sorted(glob.glob(f"{M}/{pat}"))):
        a = np.array(json.load(open(f))["metric"]["diag_rm_r2"], float)
        a = a.reshape(-1, a.shape[-1])
        a = a if a.shape[1] > a.shape[0] else a.T
        per += list(np.nanmean(a[:, -a.shape[1] // 4:], 1))
    assert len(per) == 8, (pat, len(per))
    return float(np.mean(per))


V = {n: dict(team=ps(f"lbf{n}_team_s100*.json"), drd=ps(f"fin_lbf{n}_s*.json"), raw=ps(f"fin_raw_lbf{n}_s*.json"),
             cf=ps(f"lbf{n}_teamcf_s100*.json"), it=ps(f"ippo_team_lbf{n}_s*.json"), id=ps(f"tl_abl_ippo_lbf{n}_s*.json"),
             rt=ps(f"lbf{n}_rel_team_s[0-7].json"), rg=ps(f"tl_lbf{n}_rel_gpae_s[0-7].json"), rp=ps(f"lbf{n}_rel_prds_s[0-7].json"),
             rd=ps(f"tl_lbf{n}_rel_drd_s[0-7].json")) for n in NS}
assert all(V[n]["id"][s] > V[n]["it"][s] for n in NS for s in range(8))  # caption: DRD scores higher in every seed with the IPPO critic
mean = lambda d: np.mean(list(d.values()))  # noqa: E731


def diff(a, b):
    x = np.array([a[s] - b[s] for s in range(8)])
    print(f"    {x.mean():+.3f} +- {x.std(ddof=1):.3f} ({(x > 0).sum()}/8)")
    return f"${x.mean():+.3f} \\pm {x.std(ddof=1):.3f}$"


def msd(d):
    x = np.array(list(d.values()))
    return f"${x.mean():.3f} \\pm {x.std(ddof=1):.3f}$"


def line(group, name, cells):
    return f"    {group} & {name} & " + " & ".join(cells) + " \\\\"


body = [line("Score", "Team reward", [msd(V[n]["team"]) for n in NS]),
        line("", "\\lrd{}", [msd(V[n]["drd"]) for n in NS]),
        line("", "\\lrd{}, absolute coordinates", [msd(V[n]["raw"]) for n in NS]),
        line("", "Team reward, relational critic", [msd(V[n]["cf"]) for n in NS]),
        line("", "Team reward, IPPO critic", [msd(V[n]["it"]) for n in NS]),
        line("", "\\lrd{}, IPPO critic", [msd(V[n]["id"]) for n in NS]),
        line("", "All relational: team reward", [msd(V[n]["rt"]) for n in NS]),
        line("", "All relational: GPAE", [msd(V[n]["rg"]) for n in NS]),
        line("", "All relational: PRD-MAPPO-shared", [msd(V[n]["rp"]) for n in NS]),
        line("", "All relational: \\lrd{}", [msd(V[n]["rd"]) for n in NS]), "    \\midrule",
        line("Difference", "\\lrd{}, absolute coordinates $-$ team", [diff(V[n]["raw"], V[n]["team"]) for n in NS]),
        line("", "Relational critic $-$ team", [diff(V[n]["cf"], V[n]["team"]) for n in NS]),
        line("", "IPPO critic: \\lrd{} $-$ team", [diff(V[n]["id"], V[n]["it"]) for n in NS]),
        line("", "Team reward: IPPO $-$ MAPPO critic", [diff(V[n]["it"], V[n]["team"]) for n in NS]),
        line("", "\\lrd{}: IPPO $-$ MAPPO critic", [diff(V[n]["id"], V[n]["drd"]) for n in NS]),
        line("", "All relational: \\lrd{} $-$ team", [diff(V[n]["rd"], V[n]["rt"]) for n in NS]),
        line("", "All relational: \\lrd{} $-$ GPAE", [diff(V[n]["rd"], V[n]["rg"]) for n in NS]),
        line("", "All relational: \\lrd{} $-$ PRD-MAPPO-shared", [diff(V[n]["rd"], V[n]["rp"]) for n in NS]), "    \\midrule",
        line("$R^2$", "\\lrd{}", [f"{r2(f'fin_lbf{n}_s*.json'):.3f}".replace("-", "$-$") for n in NS]),
        line("", "\\lrd{}, absolute coordinates", [f"{r2(f'fin_raw_lbf{n}_s*.json'):.3f}".replace("-", "$-$") for n in NS])]
open(f"{D}/floats/tab_app_lbfctrl.tex", "w").write("\n".join([
    "\\begin{table}[!htbp]", "  \\centering",
    "  \\caption{Input and critic controls in LBF: collection rate and paired differences, mean $\\pm$ s.d. over 8 seeds, and the",
    "  $R^2$ of \\lrd{}'s reward model on each new batch before it is fitted to it. Without a note, rewards use MAPPO's world-state critic",
    "  and \\lrd{} the relational input. Absolute coordinates: \\lrd{} with the grid coordinates in place of the relational input;",
    "  relational critic: the team reward with the relational input added to the critic's input; IPPO critic: a critic on each agent's",
    "  own observation; all relational: the relational input in the actor and critic of the team reward, GPAE, PRD-MAPPO-shared and \\lrd{}, on seeds 0 to 7. Each reward keeps",
    "  its learning rate of \\cref{tab:app-lr}. With the IPPO critic, \\lrd{} scores higher than the team",
    "  reward in every seed at every team size.}",
    "  \\label{tab:app-lbfctrl}\\label{tab:app-ippo}", "  \\footnotesize", "  \\setlength{\\tabcolsep}{4pt}",
    "  \\adjustbox{max width=\\linewidth}{\\begin{tabular}{llcccc}", "    \\toprule",
    "    & & $N=8$ & $N=16$ & $N=24$ & $N=32$ \\\\", "    \\midrule"] + body + ["    \\bottomrule", "  \\end{tabular}}", "\\end{table}"]) + "\n")
print("\n".join(body))
