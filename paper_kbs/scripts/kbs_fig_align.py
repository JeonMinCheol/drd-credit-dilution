"""Fig."""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
S = os.path.join(D, "..", "runs", "smax", "results")
DRD, INK, INK2, GRID = "#eb6834", "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({"mathtext.fontset": "stix", "font.family": "serif",
                     "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"], "font.size": 9,
                     "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
STEPS = ("5M", "7.5M", "10M")
W = 0.62   # box width; boxes span the 95% CI, the line inside is the point estimate


def tint(hexc, a, surface="#ffffff"):
    c = [int(hexc[i:i + 2], 16) for i in (1, 3, 5)]
    s_ = [int(surface[i:i + 2], 16) for i in (1, 3, 5)]
    return "#" + "".join(f"{round(a * x + (1 - a) * y):02x}" for x, y in zip(c, s_))


UNITS = [(a, f"team20_s{a - 1}" if a < 3 else f"fullteam20_s{a - 3}") for a in (1, 2, 3, 4)]

fig, axes = plt.subplots(1, 2, figsize=(5.6, 2.4))   # text width (included at \linewidth), so fonts print at size
for ax, disc, title in ((axes[0], "gamma", r"$\gamma = 0.99$"), (axes[1], "gl", r"$\gamma\lambda \approx 0.94$")):
    xs, labels, centres, pos, above = [], [], [], 0.0, {1: 0, 3: 0}
    print(f"{disc}: align(DRD GAE) - align(team GAE) [95% CI]")
    for c, step in enumerate(STEPS, 1):
        start = pos
        for a, stem in UNITS:
            d = json.load(open(f"{S}/gram_{stem}_c{c}_dual_rep_{disc}_analysis.json"))
            m, (lo, hi) = d["point_minus_team_gae"]["lrd_gae"], d["boot_full"]["lrd_gae"]["minus_team_gae_ci"]
            col = DRD if lo > 0 else INK2
            above[1 if a < 3 else 3] += lo > 0
            ax.add_patch(Rectangle((pos - W / 2, lo), W, hi - lo, facecolor=tint(col, 0.35) if a < 3 else "white",
                                   edgecolor=col, linewidth=1.0, zorder=2))
            ax.plot([pos - W / 2, pos + W / 2], [m, m], color=col, lw=1.6, solid_capstyle="butt", zorder=3)
            xs.append(pos)
            labels.append(f"a{a}")
            print(f"  {step:4s} actor {a}: {m:+.3f} [{lo:+.3f}, {hi:+.3f}]{' *' if lo > 0 else ''}  team {d['point']['team_gae']:.3f}"
                  f"  DRD {d['point']['lrd_gae']:.3f}  ref agreement {d['ref_agreement']:.2f}  chunks {d['ref_chunks']}")
            pos += 1
        centres.append((start + pos - 1) / 2)
        pos += 1.2
    print(f"  CI above zero: actors 1-2 {above[1]}/6, actors 3-4 {above[3]}/6")
    ax.axhline(0, color="#d0d0cb", lw=0.7, zorder=1)
    ax.set_xlim(-0.7, pos - 1.2 - 1 + 0.7)
    ax.autoscale(axis="y")
    ax.set_xticks(xs)
    ax.set_xticklabels(labels, fontsize=7.5)
    ax.set_title(title, fontsize=9.5, color=INK, pad=4)
    ax.grid(axis="y", color=GRID, lw=0.6)
    for step, cx in zip(STEPS, centres):
        ax.text(cx, -0.13, step, ha="center", va="top", fontsize=8.5, color=INK2, transform=ax.get_xaxis_transform())
axes[0].set_ylabel("alignment gain of DRD GAE", fontsize=9)
fig.tight_layout()
fig.savefig(f"{D}/figures/align_gain.pdf")
print("saved figures/align_gain.pdf")
