"""Learning curves."""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from tuned import swap  # 12-18: runs at the tuned learning rates

D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
S = os.path.join(D, "..", "runs", "smax", "results")
M = os.path.join(D, "..", "runs", "mpe", "results")
# colors checked with the dataviz palette validator (all checks pass); dashed = references that use simulator information
C = dict(team="#2a78d6", drd="#eb6834", dmg="#4d4d4d", stas="#6a3fb5", gpae="#e04f9c", prd="#d4a20b", lidr="#008f8c", dr="#5aa02c")
LAB = dict(team="team reward", drd="DRD", stas="STAS", gpae="GPAE", prd="PRD-MAPPO-shared", lidr="LIDR", dr="Dr.ReinforceR", dmg="individual reward")
LS = dict(dmg="--")  # every method solid, only the simulator reference dashed
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({"mathtext.fontset": "stix", "font.family": "serif",
                     "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"], "font.size": 8,
                     "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})


def load(fs, key, div=1.0):
    arrs = []
    for f in swap(fs):
        w = np.array(json.load(open(f))["metric"][key], dtype=float)
        w = w.reshape(-1, w.shape[-1])
        arrs.append((w if w.shape[1] > w.shape[0] else w.T) / div)
    return np.concatenate(arrs)


PANELS = [  # (y label, steps per update, {method: (files, metric key, divisor)})
    ("win rate", 128 * 128, {
        "team": ([f"{S}/q_team30_s{s}.json" for s in (0, 2, 4, 6)], "win_rate", 1),
        "drd": ([f"{S}/fin_30u_s{s}.json" for s in range(8)], "win_rate", 1),
        "stas": ([f"{S}/stas1_30u_s{s}.json" for s in range(8)], "win_rate", 1),
        "gpae": ([f"{S}/q_gpae30_s{s}.json" for s in range(8)], "win_rate", 1),
        "lidr": ([f"{S}/q_lidru30_s{s}.json" for s in range(8)], "win_rate", 1),
        "dr": ([f"{S}/q_dru30_s{s}.json" for s in range(8)], "win_rate", 1),
        "prd": ([f"{S}/prds30_s{s}.json" for s in range(8)], "win_rate", 1)}),
    ("team return", 16 * 128, {   # MPE spread with 32 agents, the largest team of Table 2 (12-04)
        "team": ([f"{M}/spread32_team_s{t}.json" for t in ("0123", "4567")], "returns", 32),
        "drd": ([f"{M}/fin_mpe32_s{t}.json" for t in (0, 4)], "returns", 32),
        "stas": ([f"{M}/spread32_stas1_s{t}.json" for t in ("01", "23", "45", "67")], "returns", 32),
        "gpae": ([f"{M}/spread32_gpae_s{t}.json" for t in ("01", "23", "45", "67")], "returns", 32),
        "lidr": ([f"{M}/spread32_lidr_s{t}.json" for t in ("01", "23", "45", "67")], "returns", 32),
        "dr": ([f"{M}/spread32_dr_s{t}.json" for t in ("01", "23", "45", "67")], "returns", 32),
        "prd": ([f"{M}/spread32_prds_s{t}.json" for t in ("01", "23", "45", "67")], "returns", 32)}),
    ("collection rate", 128 * 128, {   # LBF with 32 agents, the largest team of Table 2 (12-04)
        "team": ([f"{M}/lbf32_team_s100_s{s}.json" for s in range(8)], "returns", 100),
        "drd": ([f"{M}/fin_lbf32_s{s}.json" for s in range(8)], "returns", 100),
        "stas": ([f"{M}/lbf32_stas1_s{s}.json" for s in range(8)], "returns", 100),
        "gpae": ([f"{M}/lbf32_gpae_s100_s{s}.json" for s in range(8)], "returns", 100),
        "lidr": ([f"{M}/lbf32_rev_base_lidr_bin_s{s}.json" for s in range(8)], "returns", 100),
        "dr": ([f"{M}/lbf32_rev_base_dr_bin_s{s}.json" for s in range(8)], "returns", 100),
        "prd": ([f"{M}/lbf32_prds_s100_s{s}.json" for s in range(8)], "returns", 100)}),
]
PANELS = [PANELS[0], PANELS[2], PANELS[1]]  # drawn as SMAX, LBF, MPE spread: the column order of Table 2

fig, axes = plt.subplots(1, 3, figsize=(6.8, 2.25))
for ax, (ylab, spu, runs) in zip(axes, PANELS):
    for k, (fs, key, div) in runs.items():
        if not all(os.path.exists(f) for f in fs):  # a run still in progress (LBF 24 LIDR on 12-04) is drawn once its files exist
            print("skip (not yet run):", ylab, k)
            continue
        w = load(fs, key, div)
        assert w.shape[0] == 8, (ylab, k, w.shape)
        win = max(1, round(w.shape[1] / 61))
        def sm(v):  # trailing moving average; the first win - 1 points average the updates so far, so every curve starts at update 0
            c = np.cumsum(v)
            out = c / np.arange(1, len(v) + 1)
            out[win:] = (c[win:] - c[:-win]) / win
            return out
        steps = np.arange(1, w.shape[1] + 1) * spu / 1e6
        mu, se = w.mean(0), w.std(0, ddof=1) / np.sqrt(len(w))
        ax.plot(steps, sm(mu), color=C[k], lw=1.2 if k in ("drd", "team", "dmg") else 0.9, ls=LS.get(k, "-"), label=LAB[k],
                zorder=3 if k == "drd" else 2)
        ax.fill_between(steps, sm(mu - se), sm(mu + se), color=C[k], alpha=0.25 if k == "drd" else 0.15, lw=0)
    if ylab == "team return":
        lo = min(l.get_ydata().min() for l in ax.get_lines() if l.get_label() != LAB["prd"])
        hi = max(l.get_ydata().max() for l in ax.get_lines())
        ax.set_ylim(lo - 0.05 * (hi - lo), hi + 0.05 * (hi - lo))
        ax.text(0.98, 0.03, "PRD-MAPPO-shared: below the axis", transform=ax.transAxes, ha="right", va="bottom", fontsize=6, color=INK2)
    ax.set_xlabel("env. steps (M)")
    ax.set_ylabel(ylab)
    ax.grid(color=GRID, lw=0.6)
order = ["team", "drd", "stas", "gpae", "lidr", "dr", "prd"]
hl = {lab: h for ax in axes for h, lab in zip(*ax.get_legend_handles_labels())}
fig.legend([hl[LAB[k]] for k in order], [LAB[k] for k in order], loc="lower center", ncol=7, frameon=False, fontsize=6.5,
           handlelength=2.2, columnspacing=1.2)
fig.tight_layout(rect=(0, 0.09, 1, 1))
out = f"{D}/figures/learning_curves_drd.pdf"
fig.savefig(out)
fig.savefig(out.replace(".pdf", ".png"), dpi=200)
print("wrote", out)
