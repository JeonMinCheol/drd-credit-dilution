"""Figure of the sensitivity to when the decay of beta starts."""
import glob, json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
from tuned import swap  # 12-18: runs at the tuned learning rates
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
R = os.path.join(D, "..", "runs")
ENV = [("20u", "smax", "SMAX, 20 units", "Win rate"), ("27m", "smax", "27m_vs_30m", "Win rate"),
       ("lbf24", "mpe", "LBF, 24 agents", "Collection rate"), ("mpe24", "mpe", "MPE spread, 24 agents", "Return")]
SCH = [("t0", 0.0), ("t25", 0.25), ("t50", 0.5), ("t75", 0.75), ("n", 1.0)]
DRD, TEAM, INK = "#eb6834", "#2a78d6", "#333333"   # colors of the other figures
plt.rcParams.update({"mathtext.fontset": "stix", "font.family": "serif",
                     "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"], "font.size": 9,
                     "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})


def vals(e, d, s):
    out = {}
    for f in swap(sorted(glob.glob(f"{R}/{d}/results/tn_{e}_team_s*.json" if s == "team" else f"{R}/{d}/results/tn_{e}_{s}_rep_s*.json"))):
        j = json.load(open(f)); fin = j["final"] if isinstance(j["final"], list) else [j["final"]]
        sd = j["args"]["seeds"] if isinstance(j["args"]["seeds"], list) else [j["args"]["seeds"]]
        out.update({int(a): float(v) for a, v in zip(sd, fin)})
    if s == "team" and sorted(out) != [8, 9, 10, 11]:
        return None   # team reference on seeds 8-11 (cluster _sens queues, 12-06) not in yet
    assert sorted(out) == [8, 9, 10, 11], (e, s, sorted(out))
    return np.array(list(out.values()))


fig, axes = plt.subplots(1, 4, figsize=(7.0, 2.25))
for k, (ax, (e, d, title, ylab)) in enumerate(zip(axes, ENV)):
    x = np.array([u for _, u in SCH])
    v = [vals(e, d, s) for s, _ in SCH]
    m, sd = np.array([a.mean() for a in v]), np.array([a.std(ddof=1) for a in v])
    ax.axvline(0.25, color=INK, lw=0.6, ls=":", zorder=0)
    t = vals(e, d, "team")
    if t is None:
        print(title, "team reference: TBD")
    else:
        ax.axhline(t.mean(), color=TEAM, lw=1.5, ls="--", label="Team reward")
        ax.axhspan(t.mean() - t.std(ddof=1), t.mean() + t.std(ddof=1), color=TEAM, alpha=0.12, lw=0)
        print(title, f"team {t.mean():.3f}+-{t.std(ddof=1):.3f}")
    lo, hi = m - sd, m + sd
    if ylab != "Return":  # rates cannot leave [0, 1]
        lo, hi = np.clip(lo, 0, 1), np.clip(hi, 0, 1)
    ax.fill_between(x, lo, hi, color=DRD, alpha=0.22, lw=0, zorder=2)
    ax.plot(x, m, color=DRD, lw=2.2, marker="o", ms=4.5, label="DRD", zorder=3)
    ax.set_xticks(x, ["0", "0.25", "0.5", "0.75", "1"])
    ax.set_xlabel(r"Decay start $p_0$")
    ax.set_ylabel(ylab)
    ax.set_title(f"({'abcd'[k]}) {title}", fontsize=9, loc="left")
    ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4, steps=[1, 2, 5, 10]))
    ax.grid(axis="y", color="#dddddd", lw=0.5)
    ax.tick_params(colors=INK, labelsize=8)
    print(title, " ".join(f"{u}:{a:.3f}+-{b:.3f}" for u, a, b in zip(x, m, sd)))
h, lab = axes[-1].get_legend_handles_labels()
if len(h) > 1:
    fig.legend(h, lab, loc="lower center", ncol=2, frameon=False, fontsize=8, bbox_to_anchor=(0.5, 0.97))
fig.tight_layout(w_pad=0.8)
out = f"{D}/figures/sens_decay.pdf"
fig.savefig(out, bbox_inches="tight")
fig.savefig(out.replace(".pdf", ".png"), dpi=200, bbox_inches="tight")
