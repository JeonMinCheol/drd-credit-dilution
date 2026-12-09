"""Final-method (DRD, --rm-tfrac 0.5, run under its old name --rm-anneal) numbers for the KBS manuscript, paired by seed against the team reward and
the damage reward. Prints the values used in Fig. 1 and in Tables S8 (SMAX), S9 (standard maps), S11 (batch), 4 (LBF)
and S14 (MPE). Run from anywhere: python paper_kbs/scripts/kbs_final_numbers.py"""
import glob
import json
import os

import numpy as np
from scipy import stats

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "runs")
S, M = f"{R}/smax/results", f"{R}/mpe/results"


def per_seed(files, div=1.0):
    out = {}
    for f in files:
        if not os.path.exists(f):
            continue
        d = json.load(open(f))
        fin = d["final"] if isinstance(d["final"], list) else [d["final"]]
        seeds = d["args"]["seeds"] if isinstance(d["args"]["seeds"], list) else [d["args"]["seeds"]]
        for s, v in zip(seeds, fin):
            if v is not None:
                out[int(s)] = float(v) / div
    return out


def paired(a, b):
    ks = sorted(set(a) & set(b))
    d = np.array([a[k] - b[k] for k in ks])
    hw = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
    return dict(mean=d.mean(), lo=d.mean() - hw, hi=d.mean() + hw, pos=int((d > 0).sum()), n=len(d))


def f(p):
    return f"{p['mean']:+.3f} [{p['lo']:+.3f}, {p['hi']:+.3f}] ({p['pos']}/{p['n']})"


def mean(x):
    return float(np.mean(list(x.values())))


def sd(x):
    return float(np.std(list(x.values()), ddof=1))


# SMAX smacv2 scenarios (same loaders as paper/scripts/paper_numbers.py for team and damage reward)
def team_files(n):
    return [f"{S}/q_team30_s{s}.json" for s in (0, 2, 4, 6)] if n == 30 else \
           [f"{S}/scale_smacv2_{n}_units_1e7.json", f"{S}/q_team{n}_s4.json"]


def dmg_files(n):
    base = [f"{S}/q_oraref30_s{s}.json" for s in (0, 2)] if n == 30 else [f"{S}/q_oraref{n}_s0.json"]
    return base + [f"{S}/rev_oraref{n}_s{s}.json" for s in range(4, 8)]


SMAX = {}
print("SMAX final win rate (8 seeds): team | DRD | damage | DRD-team | recovered")
for n in (5, 10, 20, 30):
    t, dm = per_seed(team_files(n)), per_seed(dmg_files(n))
    drd = per_seed([f"{S}/fin_{n}u_s{s}.json" for s in range(8)])
    rec = (mean(drd) - mean(t)) / (mean(dm) - mean(t))
    SMAX[n] = dict(team=t, drd=drd, dmg=dm)
    print(f"  {n:2d} units  n={len(t)},{len(drd)},{len(dm)}  {mean(t):.3f} | {mean(drd):.3f} | {mean(dm):.3f} | "
          f"{f(paired(drd, t))} | {100 * rec:.0f}%   sd team {sd(t):.3f} drd {sd(drd):.3f} dmg {sd(dm):.3f}")

print("SMAC-style maps: team | DRD | DRD-team")
for mp, sh in (("3m", "3m"), ("8m", "8m"), ("10m_vs_11m", "10m"), ("25m", "25m"), ("27m_vs_30m", "27m")):
    t = per_seed([f"{S}/std_team_{mp}_s{s}.json" for s in range(8)])
    drd = per_seed([f"{S}/fin_{sh}_s{s}.json" for s in range(8)])
    print(f"  {mp:11s} n={len(t)},{len(drd)}  {mean(t):.3f} | {mean(drd):.3f} | {f(paired(drd, t))}")

print("Batch size at 20 units: team at 512 envs vs DRD at 128")
t512 = per_seed([f"{S}/batch_smacv2_20_units_e512.json"] + [f"{S}/batch_smacv2_20_units_e512_s{s}.json" for s in range(2, 8)])
print(f"  team 512 n={len(t512)} {mean(t512):.3f}; DRD 128 {mean(SMAX[20]['drd']):.3f}; DRD128 - team512 {f(paired(SMAX[20]['drd'], t512))}")

print("LBF collection rate: team (x100 rewards) | DRD | STAS")
for n in (8, 16):
    t = per_seed(glob.glob(f"{M}/lbf{n}_team_s100*.json"))
    drd = per_seed(glob.glob(f"{M}/fin_lbf{n}_s*.json"))
    st = per_seed(glob.glob(f"{M}/lbf{n}_stas1_s*.json"))
    ind = {8: 0.898, 16: 0.836}[n]  # individual-reward reference of Table 4
    print(f"  N={n:2d} n={len(t)},{len(drd)},{len(st)}  {mean(t):.3f} | {mean(drd):.3f} (rec {100 * (mean(drd) - mean(t)) / (ind - mean(t)):.0f}%) | "
          f"{mean(st):.3f} (rec {100 * (mean(st) - mean(t)) / (ind - mean(t)):.0f}%)  DRD-team {f(paired(drd, t))}  DRD-STAS {f(paired(drd, st))}")

print("MPE spread team return per agent: DRD - team")
for n in (3, 6, 12, 24):
    if n in (6, 24):  # spread6_team.json and spread24_team.json hold the sum over the agents (checked against the s4 files)
        t = {**per_seed([f"{M}/spread{n}_team.json"], n), **per_seed([f"{M}/spread{n}_team_s4.json"])}
    else:
        t = per_seed(glob.glob(f"{M}/spread{n}_team*.json"))
    drd = per_seed(glob.glob(f"{M}/fin_mpe{n}_s*.json"))
    if len(set(t) & set(drd)) > 1:
        print(f"  N={n:2d} n={len(set(t) & set(drd))}  team {mean(t):.2f}  DRD {mean(drd):.2f}  {f(paired(drd, t))}")
    else:
        print(f"  N={n:2d} pending (DRD seeds {sorted(drd)})")

json.dump({str(n): {k: v for k, v in SMAX[n].items()} for n in SMAX},
          open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "figdata", "fig1_smax_per_seed.json"), "w"), indent=1)

print("Baselines: DRD - method (SMAX, 8 seeds)")
for kind, pat in (("dru", "q_dru{n}"), ("lidru", "q_lidru{n}"), ("gpae", "q_gpae{n}"), ("prd", "prds{n}")):  # 30 units and PRD 5/10/30: batch P (12-03)
    for n in (5, 10, 20, 30):
        b = per_seed([f"{S}/{pat.format(n=n)}_s{s}.json" for s in range(8)])
        print(f"  {kind:5s} {n:2d}u n={len(b)} mean {mean(b):.3f}  method-team {f(paired(b, SMAX[n]['team']))}  DRD-method {f(paired(SMAX[n]['drd'], b))}")

print("Ablation at 20 units: variant - DRD")
old = per_seed([f"{S}/q_lrdu20_s{s}.json" for s in (0, 4)])
print(f"  team - DRD {f(paired(SMAX[20]['team'], SMAX[20]['drd']))};  first factor only - DRD {f(paired(old, SMAX[20]['drd']))}")

print("MPE reward-model R2 (mean over the last quarter of training, then over seeds)")
for n in (3, 6, 12, 24):
    r2 = []
    for fn in glob.glob(f"{M}/fin_mpe{n}_s*.json"):
        a = np.array(json.load(open(fn))["metric"]["diag_rm_r2"], dtype=float)
        a = a if a.shape[0] < a.shape[1] else a.T
        r2 += list(a[:, -a.shape[1] // 4:].mean(1))
    print(f"  N={n:2d} " + (f"R2 {np.mean(r2):.2f} (seeds {len(r2)})" if r2 else "pending"))

print("STAS in SMAX (official port, 1 layer): mean | STAS - team | DRD - STAS")
for n in (5, 10, 20, 30):
    st = per_seed([f"{S}/stas1_{n}u_s{s}.json" for s in range(8)])
    print(f"  {n:2d}u n={len(st)} {mean(st):.3f} | {f(paired(st, SMAX[n]['team']))} | {f(paired(SMAX[n]['drd'], st))}")
st16 = per_seed(glob.glob(f"{M}/lbf16_stas1_s*.json")); t16 = per_seed(glob.glob(f"{M}/lbf16_team_s100*.json"))
d16 = per_seed(glob.glob(f"{M}/fin_lbf16_s*.json"))
print(f"LBF16 STAS n={len(st16)} {mean(st16):.3f} rec {100 * (mean(st16) - mean(t16)) / (0.836 - mean(t16)):.0f}%  DRD-STAS {f(paired(d16, st16))}")

print("Team-reward tuning at 20 units (8 seeds): setting | setting - default")
for k in ("lr1e3", "lr4e3", "ep8"):
    t = per_seed([f"{S}/rev_tune_{k}_team20_s{s}.json" for s in range(8)])
    print(f"  {k:6s} n={len(t)} {mean(t):.3f} | {f(paired(t, SMAX[20]['team']))}")

print("Ablation at 20 units: variant | variant - DRD")
rows = (("shuffled damage", [f"{S}/oracle_shuffled_smacv2_20_units.json"] + [f"{S}/oracle_shuffled_smacv2_20_units_s{s}.json" for s in range(4, 8)]),
        ("own-action part (actc)", [f"{S}/fin_abl_actc20_s{s}.json" for s in range(8)]),
        ("state part (so)", [f"{S}/fin_abl_so20_s{s}.json" for s in range(8)]),
        ("PB", [f"{S}/fin_abl_pb20_s{s}.json" for s in range(8)]),
        ("beta=1 x second factor", [f"{S}/abl_b120_s{s}.json" for s in range(8)]),
        ("beta=0.5 x second factor", [f"{S}/fin_abl_b05_20u_s{s}.json" for s in range(8)]),
        ("IPPO critic, team", [f"{S}/ippo_team_smacv2_20_units_s{s}.json" for s in range(8)]),
        ("IPPO critic, DRD", [f"{S}/fin_abl_ippo20_s{s}.json" for s in range(8)]))
AB = {}
for lab, fs in rows:
    v = per_seed(fs); AB[lab] = v
    print(f"  {lab:24s} n={len(v)} {mean(v):.3f} | {f(paired(v, SMAX[20]['drd']))}")
print(f"  IPPO: DRD - team (both IPPO critic) {f(paired(AB['IPPO critic, DRD'], AB['IPPO critic, team']))};  IPPO-DRD - MAPPO team {f(paired(AB['IPPO critic, DRD'], SMAX[20]['team']))}")
