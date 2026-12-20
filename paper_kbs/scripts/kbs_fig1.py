"""Fig."""
import collections
import csv
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
C = dict(team="#2a78d6", drd="#eb6834", dmg="#1baf7a")          # dataviz palette, validated (light)
MK = dict(team="o", drd="s", dmg="^")
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({"mathtext.fontset": "stix", "font.family": "serif",
                     "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"], "font.size": 8,
                     "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})

smax = json.load(open(f"{D}/figdata/fig1_smax_per_seed.json"))
Ns = [5, 10, 20, 30]

rows = [r for r in csv.DictReader(open(f"{D}/figdata/panel_a_snr_raw.csv")) if r["discount"] == "gl"]
snr = collections.defaultdict(lambda: collections.defaultdict(dict))   # signal -> N -> (actor, checkpoint) -> snr
for r in rows:
    snr[r["signal"]][int(r["N"])][(r["actor"], r["checkpoint"])] = float(r["snr"])   # drops the duplicated rows
rng = np.random.default_rng(0)


def snr_stats(sig, n):
    by = collections.defaultdict(list)
    for (a, _), v in snr[sig][n].items():
        by[a].append(v)
    actors = sorted(by)
    allv = [v for a in actors for v in by[a]]
    assert len(actors) == 4 and len(allv) == 12, (sig, n, len(actors), len(allv))
    bs = [np.mean([v for a in rng.choice(actors, len(actors)) for v in by[a]]) for _ in range(4000)]
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return np.mean(allv), lo, hi


fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.6, 2.45))
for k, lab in (("team", "team reward"), ("drd", "DRD"), ("dmg", "individual reward")):
    m = [np.mean(list(smax[str(n)][k].values())) for n in Ns]
    s = [np.std(list(smax[str(n)][k].values()), ddof=1) for n in Ns]
    assert all(len(smax[str(n)][k]) == 8 for n in Ns), k
    ax1.errorbar(Ns, m, yerr=s, color=C[k], lw=1.5, marker=MK[k], ms=4.5, capsize=2, label=lab, mec="white", mew=0.7)
    ax1.annotate(lab, (Ns[-1], m[-1]), xytext=(5, {"team": -1, "drd": -5, "dmg": 4}[k]), textcoords="offset points",
                 color=INK2, fontsize=7, va="center")
ax1.set_xticks(Ns)
ax1.set_xlim(3, 38)
ax1.set_xlabel("number of agents $N$")
ax1.set_ylabel("final win rate")
ax1.set_title("(a) SMAX, fixed training budget", fontsize=8, color=INK, loc="left")
ax1.grid(axis="y", color=GRID, lw=0.6)

N3 = [5, 10, 20, 30]
for sig, k, lab in (("team_gae", "team", "team GAE"), ("lrd_gae", "drd", r"DRD GAE ($\beta=1$)")):
    st = [snr_stats(sig, n) for n in N3]
    m = np.array([x[0] for x in st])
    err = np.array([[x[0] - x[1] for x in st], [x[2] - x[0] for x in st]])

    ax2.errorbar(N3, m, yerr=err, color=C[k], lw=1.5, ls="--", marker=MK[k], ms=4.5, capsize=2, label=lab, mfc="white", mec=C[k], mew=1.0)
    ax2.annotate(lab, (N3[-1], m[-1]), xytext=(5, 0), textcoords="offset points", color=INK2, fontsize=7, va="center")
ax2.set_yscale("log")
ax2.set_xticks(N3)
ax2.set_xlim(3, 38)
ax2.set_xlabel("number of agents $N$")
ax2.set_ylabel("SNR of the policy gradient")
ax2.set_title("(b) frozen team-reward actors", fontsize=8, color=INK, loc="left")
ax2.grid(axis="y", color=GRID, lw=0.6, which="major")
fig.tight_layout(w_pad=2.0)
out = f"{D}/figures/fig1_dilution.pdf"
fig.savefig(out)
fig.savefig(out.replace(".pdf", ".png"), dpi=200)
print("wrote", out)
