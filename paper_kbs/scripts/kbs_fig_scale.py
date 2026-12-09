"""Team-size figure for the KBS manuscript."""
import glob
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
S = os.path.join(D, "..", "runs", "smax", "results")
M = os.path.join(D, "..", "runs", "mpe", "results")
C = dict(team="#2a78d6", drd="#eb6834")   # the colors of Fig. 2
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({"mathtext.fontset": "stix", "font.family": "serif",
                     "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"], "font.size": 8,
                     "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})


def load(fs, key, div=1.0):
    arrs = []
    for f in fs:
        w = np.array(json.load(open(f))["metric"][key], dtype=float)
        w = w.reshape(-1, w.shape[-1])
        arrs.append((w if w.shape[1] > w.shape[0] else w.T) / div)
    return np.concatenate(arrs)


def sm(v, win):
    c = np.cumsum(v)
    out = c / np.arange(1, len(v) + 1)
    out[win:] = (c[win:] - c[:-win]) / win
    return out


def smax_team(n):
    return ([f"{S}/q_team30_s{s}.json" for s in (0, 2, 4, 6)] if n == 30 else
            [f"{S}/scale_smacv2_{n}_units_1e7.json", f"{S}/q_team{n}_s4.json"])


TASKS = [("SMAX", n, smax_team(n), [f"{S}/fin_{n}u_s{s}.json" for s in range(8)], "win_rate", 1) for n in (5, 10, 20, 30)]
TASKS += [("MPE spread", n, [f"{M}/spread{n}_team.json", f"{M}/spread{n}_team_s4.json"] if n < 32 else
           [f"{M}/spread32_team_s0123.json", f"{M}/spread32_team_s4567.json"],
           [f"{M}/fin_mpe{n}_s0.json", f"{M}/fin_mpe{n}_s4.json"], "returns", n) for n in (6, 12, 24, 32)]
TASKS += [("LBF", n, sorted(glob.glob(f"{M}/lbf{n}_team_s100*.json")), sorted(glob.glob(f"{M}/fin_lbf{n}_s*.json")),
           "returns", 100) for n in (8, 16, 24, 32)]

fig = plt.figure(figsize=(6.8, 2.1))   # one row of SMAX panels; the bar panel (e) was dropped
gs = fig.add_gridspec(1, 4, wspace=0.32)
rows = []
for bench, n, tf, df, key, div in TASKS:
    t, d = load(tf, key, div), load(df, key, div)
    assert t.shape[0] == 8 and d.shape[0] == 8, (bench, n, t.shape, d.shape)
    win = max(1, round(t.shape[1] / 61))
    target = t.mean(0)[-win:].mean()  # team reward's final score over its own run
    U = min(t.shape[1], d.shape[1])  # final-setting SMAX runs stop at 608 updates (checkpoints every 152), the team runs at 610
    t, d = t[:, :U], d[:, :U]
    dm = sm(d.mean(0), win)
    hit = int(np.argmax(dm >= target)) if (dm >= target).any() else None
    rows.append((bench, n, None if hit is None else (hit + 1) / U))
    if bench == "SMAX":
        ax = fig.add_subplot(gs[0, (5, 10, 20, 30).index(n)])
        steps = np.arange(1, U + 1) * 128 * 128 / 1e6
        for k, w in (("team", t), ("drd", d)):
            mu, se = w.mean(0), w.std(0, ddof=1) / np.sqrt(len(w))
            ax.plot(steps, sm(mu, win), color=C[k], lw=1.2, label="team reward" if k == "team" else "DRD", zorder=3 if k == "drd" else 2)
            ax.fill_between(steps, sm(mu - se, win), sm(mu + se, win), color=C[k], alpha=0.25 if k == "drd" else 0.15, lw=0)
        ax.set_ylim(0, 0.92)
        ax.text(0.03, 0.97, "(" + "abcd"[(5, 10, 20, 30).index(n)] + ")", transform=ax.transAxes, va="top", fontsize=8, color=INK)
        ax.set_xlabel("env. steps (M)")
        if n == 5:
            ax.set_ylabel("win rate")
        ax.grid(color=GRID, lw=0.6)
        if hit is not None:   # dotted: the team reward's final score; dot: where DRD first reaches it, with the step saving
            ax.axhline(target, color=INK2, lw=0.7, ls=":", zorder=1)
            ax.plot(steps[hit], dm[hit], "o", ms=4, color=C["drd"], mec="white", mew=0.8, zorder=4)
            ax.text(steps[hit] + 0.5, target - 0.05, f"\u00d7{U / (hit + 1):.1f}", ha="left", va="top", fontsize=7, color=INK)

assert all(f is not None for _, _, f in rows), rows
tab, prev = [], None   # every team size, as a supplementary table (the figure marks SMAX only)
for b, n, f in rows:
    if prev is not None and b != prev:
        tab.append("    \\addlinespace[3pt]")
    tab.append(f"    {b if b != prev else ''} & {n} & {100 * f:.0f}\\% & $\\times{1 / f:.1f}$ \\\\")
    prev = b
open(f"{D}/floats/tab_app_speed.tex", "w").write("\n".join([
    "\\begin{table}[!htbp]", "  \\centering",
    "  \\caption{Training that \\lrd{} needs before its curve first reaches the team reward's final score, as a fraction of training",
    "  and as how many times fewer environment steps this takes, for every team size of \\cref{tab:main} where \\lrd{} ends above",
    "  the team reward. Curves as in \\cref{fig:scale}.}",
    "  \\label{tab:app-speed}", "  \\small", "  \\begin{tabular}{lrrr}", "    \\toprule",
    "    Benchmark & $N$ & Training needed & Fewer steps \\\\", "    \\midrule"] + tab + [
    "    \\bottomrule", "  \\end{tabular}", "\\end{table}"]) + "\n")
h, lab = fig.axes[0].get_legend_handles_labels()
fig.legend(h, lab, loc="lower center", ncol=2, frameon=False, fontsize=7, bbox_to_anchor=(0.5, 0.97))
out = f"{D}/figures/scale_curves_drd.pdf"
fig.savefig(out, bbox_inches="tight")
fig.savefig(out.replace(".pdf", ".png"), dpi=200, bbox_inches="tight")
print("wrote", out)
for b, n, f in rows:
    print(f"  {b} {n}: {100 * f:.1f}% (x{1 / f:.1f})")
