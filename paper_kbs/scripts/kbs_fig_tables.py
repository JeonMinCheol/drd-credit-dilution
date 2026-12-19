"""Figures that replace three body tables of the KBS manuscript."""
import glob
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from tuned import swap  # 12-18: runs at the tuned learning rates  # noqa: E402

D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
S = os.path.join(D, "..", "runs", "smax", "results")
M = os.path.join(D, "..", "runs", "mpe", "results")
C = dict(team="#2a78d6", drd="#eb6834", stas="#6a3fb5", gpae="#e04f9c", prd="#d4a20b", lidr="#008f8c", dr="#5aa02c")   # as Fig. 2
LAB = dict(team="team reward", drd="DRD", stas="STAS", gpae="GPAE", lidr="LIDR", dr="Dr.ReinforceR", prd="PRD-MAPPO-shared")
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({"mathtext.fontset": "stix", "font.family": "serif",
                     "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"], "font.size": 8,
                     "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})


def save(fig, name):
    out = f"{D}/figures/{name}.pdf"
    fig.savefig(out, bbox_inches="tight")
    fig.savefig(out.replace(".pdf", ".png"), dpi=200, bbox_inches="tight")
    print("wrote", out)


def letter(ax, s):
    ax.text(-0.02, 1.04, s, transform=ax.transAxes, fontsize=8, color=INK, ha="left", va="bottom")


# ---- (1) diagnosis ---------------------------------------------------------------------------------------------------
fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.8, 2.3), gridspec_kw=dict(width_ratios=[1.25, 1.0], wspace=0.55))
rows = [("team reward, 128", 0.687, C["team"]), ("team reward, 512", 0.812, C["team"]),
        ("512, actor loss on a quarter", 0.701, "#8db6ea"), ("512, critic loss on a quarter", 0.804, "#8db6ea"),
        ("individual reward, 128", 0.855, "#4d4d4d"), ("teammate's individual reward, 128", 0.000, "#9a9a96")]
y = np.arange(len(rows))[::-1]
a1.barh(y, [v for _, v, _ in rows], color=[c for _, _, c in rows], height=0.62, zorder=2)
for yi, (_, v, _) in zip(y, rows):
    a1.text(v + 0.012, yi, f"{v:.3f}", va="center", fontsize=6.5, color=INK2)
a1.set_yticks(y, [r for r, _, _ in rows], fontsize=7)
a1.set_xlim(0, 1.0)
a1.set_xlabel("win rate at 20 units")
a1.set_ylabel("reward, environments per update")
a1.grid(axis="x", color=GRID, lw=0.6, zorder=0)
letter(a1, "(a)")
N = np.array([5, 10, 20])
team5, team10 = np.array([5.4, 8.2, 7.3]), np.array([8.2, 8.0, 7.1])   # teammates' actions, 5M / 10M checkpoints
own5, own10 = np.array([2.6, 1.3, 0.7]), np.array([3.4, 1.6, 0.7])    # own action
for v5, v10, col, lab in ((team5, team10, "#008f8c", "teammates' actions"), (own5, own10, "#6a3fb5", "own action")):
    a2.plot(N, (v5 + v10) / 2, color=col, lw=1.1, label=lab, zorder=2)
    a2.scatter(N, v5, s=16, color=col, zorder=3)
    a2.scatter(N, v10, s=16, facecolors="white", edgecolors=col, linewidths=1.0, zorder=3)
g = (own5[0] + own10[0]) / 2 * N[0] / N
a2.plot(N, g, color=INK2, lw=0.8, ls="--", zorder=1)
a2.text(20.5, g[-1], r"$\propto 1/N$", fontsize=7, color=INK2, va="center")
a2.set_xscale("log")
a2.set_yscale("log")
a2.set_xticks(N, [str(n) for n in N])
a2.set_yticks([0.5, 1, 2, 5, 10], ["0.5", "1", "2", "5", "10"])
a2.minorticks_off()
a2.set_xlim(4.3, 26)
a2.set_ylim(0.45, 13)
a2.set_xlabel("units $N$")
a2.set_ylabel("share of return variance (%)")
a2.grid(color=GRID, lw=0.6)
a2.legend(frameon=False, fontsize=6.5, loc="lower left", handlelength=1.6)
letter(a2, "(b)")
save(fig, "diag_controls")


# ---- (2) credit methods against team size ------------------------------------------------------------------------
def per_seed(files):
    out = {}
    for f in swap(files):
        if not os.path.exists(f):
            continue
        d = json.load(open(f))
        fin = d["final"] if isinstance(d["final"], list) else [d["final"]]
        sd = d["args"]["seeds"] if isinstance(d["args"]["seeds"], list) else [d["args"]["seeds"]]
        for s, v in zip(sd, fin):
            out[int(s)] = float(v)
    return np.array(list(out.values()))


def smax_files(k, n):
    if k == "team":
        return ([f"{S}/q_team30_s{s}.json" for s in (0, 2, 4, 6)] if n == 30 else
                [f"{S}/scale_smacv2_{n}_units_1e7.json", f"{S}/q_team{n}_s4.json"])
    pat = dict(drd="fin_{n}u", stas="stas1_{n}u", gpae="q_gpae{n}", lidr="q_lidru{n}", dr="q_dru{n}", prd="prds{n}")[k]
    return [f"{S}/{pat.format(n=n)}_s{s}.json" for s in range(8)]


def lbf_files(k, n):
    pat = dict(team="lbf{n}_team_s100", drd="fin_lbf{n}", stas="lbf{n}_stas1", gpae="lbf{n}_gpae_s100",
               lidr="lbf{n}_rev_base_lidr_bin", dr="lbf{n}_rev_base_dr_bin", prd="lbf{n}_prds_s100")[k]
    return sorted(glob.glob(f"{M}/{pat.format(n=n)}" + ("*.json" if k in ("team", "prd") else "_s*.json")))   # LBF 8 team and PRD files have no _s<seed> suffix


ORDER = ["team", "drd", "stas", "gpae", "lidr", "dr", "prd"]
fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.35), gridspec_kw=dict(wspace=0.28))
for ax, (sizes, files, ylab, xl, let) in zip(axes, (((5, 10, 20, 30), smax_files, "win rate", "units", "(a) SMAX"),
                                                   ((8, 16, 24, 32), lbf_files, "collection rate", "agents", "(b) LBF"))):
    for k in ORDER:
        vals = [per_seed(files(k, n)) for n in sizes]
        assert all(len(v) == 8 for v in vals), (ylab, k, [len(v) for v in vals])
        print(f"  {ylab} {k}: " + " ".join(f"{v.mean():.3f}" for v in vals))
        mu = np.array([v.mean() for v in vals])
        se = np.array([v.std(ddof=1) / np.sqrt(len(v)) for v in vals])
        ax.errorbar(sizes, mu, yerr=se, color=C[k], lw=1.2 if k in ("team", "drd") else 0.9, marker="o", ms=3.2,
                    capsize=1.6, elinewidth=0.8, label=LAB[k], zorder=3 if k == "drd" else 2)
    ax.set_xticks(sizes)
    ax.set_xlabel(xl)
    ax.set_ylabel(ylab)
    ax.set_ylim(0, 0.92)
    ax.grid(color=GRID, lw=0.6)
    letter(ax, let)
h, lab = axes[0].get_legend_handles_labels()
fig.legend(h, lab, loc="upper center", ncol=7, frameon=False, fontsize=6.5, bbox_to_anchor=(0.5, -0.03), handlelength=1.8)
save(fig, "baselines_size")

# ---- (3) reward models of the four methods that learn one -------------------------
U = np.array([5, 10, 20, 30])
RMPAT = dict(drd="fin_{n}u", stas="stas1_{n}u", lidr="q_lidru{n}", dr="q_dru{n}")


def lastq(pat, key):  # mean over the last quarter of training, then over the 8 seeds (as Table S2)
    v = []
    for n in U:
        per = []
        for s in range(8):
            a = np.array(json.load(open(swap([f"{S}/{pat.format(n=n)}_s{s}.json"])[0]))["metric"][key], float)
            a = a.reshape(-1, a.shape[-1])
            a = a if a.shape[1] > a.shape[0] else a.T
            per += list(np.nanmean(a[:, -a.shape[1] // 4:], 1))
        v.append(np.mean(per))
    return np.array(v)


PRM = json.load(open(f"{S}/rev_rm_params.json"))  # runs/smax/rev_rm_params.py (DRD and STAS counts equal Table S2)
RM = {k: dict(r2=lastq(p, "diag_rm_r2"), corr=lastq(p, "diag_rm_corr"),
              prm=np.array([PRM[f"smacv2_{n}_units"][k] for n in U]) / 1e3) for k, p in RMPAT.items()}
# Table S2 (kbs_fill_b1.py) takes these values from the same files and lastq; STAS, LIDR and Dr.ReinforceR are their 12-18 reruns
for k in RM:
    print(f"  {k:5s} R2 {np.round(RM[k]['r2'], 2)}  corr {np.round(RM[k]['corr'], 2)}  params(k) {np.round(RM[k]['prm'], 1)}")
fig, axes = plt.subplots(1, 3, figsize=(6.8, 2.2), gridspec_kw=dict(wspace=0.42))
for ax, (key, ylab, let) in zip(axes, (("r2", "$R^2$ for the team reward", "(a)"), ("corr", "correlation with own damage", "(b)"),
                                       ("prm", "parameters (thousands)", "(c)"))):
    for k in ("drd", "stas", "lidr", "dr"):
        ax.plot(U, RM[k][key], color=C[k], lw=1.2 if k == "drd" else 0.9, marker="o", ms=3.2, label=LAB[k], zorder=3 if k == "drd" else 2)
    ax.set_xticks(U)
    ax.set_xlabel("units")
    ax.set_ylabel(ylab)
    if key == "prm":
        ax.set_yscale("log")
        ax.set_ylim(25, 1000)
        ax.set_yticks([30, 100, 300, 1000], ["30", "100", "300", "1000"])
        ax.minorticks_off()
    else:
        ax.set_ylim(0, 1.0)
    ax.grid(color=GRID, lw=0.6)
    letter(ax, let)
h, lab = axes[0].get_legend_handles_labels()
fig.legend(h, lab, loc="upper center", ncol=4, frameon=False, fontsize=6.5, bbox_to_anchor=(0.5, -0.06), handlelength=1.8)
save(fig, "rm_fit_cost")
