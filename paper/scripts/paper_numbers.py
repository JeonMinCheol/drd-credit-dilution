"""Recompute every number and figure of the paper-A draft from the raw result files.

usage: python paper/scripts/paper_numbers.py
writes paper/generated/numbers.json and paper/figures/*.pdf, and prints the tables.
Paired differences are by seed (same seed = same environment and initialisation keys), with t-based 95% CIs.
"""
import os as _os
_ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", ".."))  # repository root
import json
import os

import numpy as np
from scipy import stats

R = f"{_ROOT}/runs"
S = f"{R}/smax/results"
M = f"{R}/mpe/results"
OUT = f"{_ROOT}/paper"
os.makedirs(f"{OUT}/generated", exist_ok=True)
os.makedirs(f"{OUT}/figures", exist_ok=True)
NUM = {}


def per_seed(files, div=None):
    """seed -> final value over several result files (each holds a list of seeds)."""
    out = {}
    for f in files:
        d = json.load(open(f))
        fin = d["final"] if isinstance(d["final"], list) else [d["final"]]
        seeds = d["args"]["seeds"]
        k = (div or {}).get(os.path.basename(f), 1.0)
        for s, v in zip(seeds, fin):
            out[int(s)] = float(v) / k
    return out


def summary(x):
    v = np.array(list(x.values()))
    return dict(mean=float(v.mean()), sd=float(v.std(ddof=1)) if len(v) > 1 else 0.0, n=len(v))


def paired(a, b):
    """a - b over common seeds: mean, t 95% CI, count of positive seeds."""
    ks = sorted(set(a) & set(b))
    d = np.array([a[k] - b[k] for k in ks])
    hw = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
    return dict(mean=float(d.mean()), lo=float(d.mean() - hw), hi=float(d.mean() + hw), pos=int((d > 0).sum()), n=len(d))


def fmt_p(p):
    return f"{p['mean']:+.3f} [{p['lo']:+.3f}, {p['hi']:+.3f}] ({p['pos']}/{p['n']})"


# ---------------------------------------------------------------- SMAX win rates
def smax_files(kind, n):
    if kind == "team":
        return [f"{S}/q_team30_s{s}.json" for s in (0, 2, 4, 6)] if n == 30 else \
               [f"{S}/scale_smacv2_{n}_units_1e7.json", f"{S}/q_team{n}_s4.json"]
    if kind == "lrd":
        return [f"{S}/q_lrdu30_s{s}.json" for s in (0, 2, 4, 6)] if n == 30 else [f"{S}/q_lrdu{n}_s{s}.json" for s in (0, 4)]
    if kind == "oracle":  # seeds 0-3, plus seeds 4-7 (one per file, added 11/28 for the 8-seed oracle) where they exist
        base = [f"{S}/q_oraref30_s{s}.json" for s in (0, 2)] if n == 30 else [f"{S}/q_oraref{n}_s0.json"]
        return base + [f for f in (f"{S}/rev_oraref{n}_s{s}.json" for s in range(4, 8)) if os.path.exists(f)]
    if kind in ("dr", "lidr"):  # main baselines: same reward-model budget as LRD (128 Adam steps), 8 seeds
        return [f"{S}/q_{kind}u{n}_s{s}.json" for s in range(8)]
    if kind in ("dr32", "lidr32"):  # earlier budget (32 steps), comparator of the appendix-D weight experiment
        return [f"{S}/q_{kind[:-2]}{n}_s{s}.json" for s in (0, 4)]
    raise KeyError(kind)


smax = {}
for n in (5, 10, 20, 30):
    smax[n] = {k: per_seed(smax_files(k, n)) for k in ("team", "lrd", "oracle")}
    if n <= 20:
        smax[n].update({k: per_seed(smax_files(k, n)) for k in ("dr", "lidr", "dr32", "lidr32")})
smax[20]["prd"] = per_seed([f"{S}/prds20_s{s}.json" for s in range(8)])  # --prd-scale, A6000
# IPPO-style critic on the agent's own observation (--critic-input local), added 11/27; one seed per file
for n in (5, 10, 20, 30):
    sd = range(8) if n >= 20 else range(4)
    smax[n]["ippo"] = per_seed([f"{S}/ippo_team_smacv2_{n}_units_s{s}.json" for s in sd])
    smax[n]["ippo_lrd"] = per_seed([f"{S}/ippo_lrd_smacv2_{n}_units_s{s}.json" for s in sd])
print("SMAX final win rate (mean over seeds) and paired differences vs team")
NUM["smax"] = {}
for n, d in smax.items():
    row = {k: summary(v) for k, v in d.items()}
    row["lrd_minus_team"] = paired(d["lrd"], d["team"])
    row["oracle_minus_team"] = paired(d["oracle"], d["team"])
    row["recovery"] = (row["lrd"]["mean"] - row["team"]["mean"]) / (row["oracle"]["mean"] - row["team"]["mean"])
    for k in ("dr", "lidr", "prd", "prd_return"):
        if k in d:
            row[f"{k}_minus_team"] = paired(d[k], d["team"])
            row[f"lrd_minus_{k}"] = paired(d["lrd"], d[k])
    if "ippo" in d:
        row["ippo_minus_team"] = paired(d["ippo"], d["team"])
        row["ippo_lrd_minus_ippo"] = paired(d["ippo_lrd"], d["ippo"])
        row["ippo_lrd_minus_team"] = paired(d["ippo_lrd"], d["team"])
        print(f"  {n}u IPPO {row['ippo']['mean']:.3f} IPPO+LRD {row['ippo_lrd']['mean']:.3f}  IPPO-team {fmt_p(row['ippo_minus_team'])}"
              f"  IPPO+LRD-IPPO {fmt_p(row['ippo_lrd_minus_ippo'])}  IPPO+LRD-team {fmt_p(row['ippo_lrd_minus_team'])}")
    NUM["smax"][n] = row
    print(f"  {n}u: " + "  ".join(f"{k} {row[k]['mean']:.3f}(n={row[k]['n']})" for k in d)
          + f"\n       LRD-team {fmt_p(row['lrd_minus_team'])}  oracle-team {fmt_p(row['oracle_minus_team'])}"
          + f"  recovery {row['recovery']:.0%}"
          + "".join(f"\n       {k}-team {fmt_p(row[f'{k}_minus_team'])}  LRD-{k} {fmt_p(row[f'lrd_minus_{k}'])}"
                    for k in ("dr", "lidr", "prd", "prd_return") if k in d))

# ---------------------------------------------------------------- MPE (returns; three pre-fix files logged x N)
MPE_DIV = {"spread6_team.json": 6, "spread24_team.json": 24, "spread6_lrd.json": 6}
NUM["mpe"] = {}
print("MPE simple_spread team return")
for n in (3, 6, 12, 24):
    t = per_seed([f"{M}/spread{n}_team.json", f"{M}/spread{n}_team_s4.json"], MPE_DIV)
    l = per_seed([f"{M}/spread{n}_lrd.json", f"{M}/spread{n}_lrd_s4.json"], MPE_DIV)
    NUM["mpe"][n] = dict(team=summary(t), lrd=summary(l), lrd_minus_team=paired(l, t))
    print(f"  N={n}: team {summary(t)['mean']:.2f} lrd {summary(l)['mean']:.2f}  diff {fmt_p(paired(l, t))}"
          f"  [team seeds {np.round(list(t.values()), 1)}]")

# ---------------------------------------------------------------- LBF
def lbf(name, n):
    if n == 16:
        return per_seed([f"{M}/lbf16_{name}_s100_s{s}.json" for s in (0, 2, 4, 6)])
    return per_seed([f"{M}/lbf{n}_{name}_s100.json"])


LBF_METHODS = {8: ["team", "lrd", "cfent", "cfentr", "cfentev", "cfentevr", "cfsim", "oracle", "lrdev",
                   "cfsim_mag06", "cfsim_fp017", "cfsim_fponly017", "cfsim_both"],
               16: ["team", "lrd", "cfent", "cfentev", "cfentevr", "cfsim", "oracle"],
               4: ["team", "lrd", "oracle"]}
lb = {n: {m: lbf(m, n) for m in ms} for n, ms in LBF_METHODS.items()}
NUM["lbf"] = {}
print("LBF food fraction")
for n, d in lb.items():
    row = {m: summary(v) for m, v in d.items()}
    pairs = [("lrd", "team"), ("cfent", "lrd"), ("cfentevr", "cfent"), ("cfentevr", "cfentr"), ("cfentevr", "lrd"),
             ("cfentevr", "team"), ("lrdev", "lrd"), ("cfsim_mag06", "cfsim"), ("cfsim_fp017", "cfsim"),
             ("cfsim_both", "cfsim")]
    for a, b in pairs:
        if a in d and b in d:
            row[f"{a}-{b}"] = paired(d[a], d[b])
    if "cfent" in d:
        gap = row["oracle"]["mean"] - row["team"]["mean"]
        row["recovery"] = {m: (row[m]["mean"] - row["team"]["mean"]) / gap for m in ("lrd", "cfent", "cfentevr", "cfsim") if m in row}
    NUM["lbf"][n] = row
    print(f"  N={n}: " + "  ".join(f"{m} {row[m]['mean']:.3f}" for m in d))
    for a, b in pairs:
        if f"{a}-{b}" in row:
            print(f"       {a} - {b}: {fmt_p(row[f'{a}-{b}'])}")
    if "recovery" in row:
        print("       recovery " + "  ".join(f"{k} {v:.0%}" for k, v in row["recovery"].items()))
ens = {k: per_seed([f"{M}/lbf8_{k}_s100_5s.json"]) for k in ("cfens3", "cfens3p", "cfens3z1", "cfens3z05")}
NUM["lbf_ensemble"] = {k: summary(v) for k, v in ens.items()}
print("  ensemble gate N=8 (5 seeds): " + "  ".join(f"{k} {summary(v)['mean']:.3f}" for k, v in ens.items()))

# size-matched error injection (N=8): r = injected squared error / squared exact credit; magnitude noise CV c has r = c^2,
# --cf-false-rel r sets the spurious rate per step so that its expected squared error is r times that of the exact credit
DOSE = {0.09: ("cfsim_mag03", "cfsim_rel009"), 0.36: ("cfsim_mag06", "cfsim_rel036"), 1.0: ("cfsim_mag10", "cfsim_rel100"),
        2.25: ("cfsim_mag15", "cfsim_rel225")}


def inj_diag(name):
    """realised injection size from the diag_inj_* metrics: mean over seeds of the mean over all updates and the last quarter."""
    f = f"{M}/lbf8_{name}_s100.json"
    if not os.path.exists(f):
        return None
    m = {k: np.asarray(v) for k, v in json.load(open(f))["metric"].items() if k.startswith("diag_inj")}
    if not m:
        return None
    q = m["diag_inj_rel2"].shape[1] // 4
    return {k: dict(all=float(v.mean()), last_q=float(v[:, -q:].mean()), first_q=float(v[:, :q].mean())) for k, v in m.items()}


exact = lb[8]["cfsim"]
NUM["lbf_dose_matched"] = {}
print("LBF size-matched error injection (N=8)")
for r, (mag, fp) in DOSE.items():
    row = {}
    for kind, name in (("magnitude", mag), ("spurious", fp)):
        if os.path.exists(f"{M}/lbf8_{name}_s100.json"):
            v = lbf(name, 8)
            row[kind] = dict(summary(v), minus_exact=paired(v, exact), diag=inj_diag(name) or inj_diag(name + "d"))
    if len(row) == 2:
        row["spurious_minus_magnitude"] = paired(lbf(fp, 8), lbf(mag, 8))
    NUM["lbf_dose_matched"][r] = row
    print(f"  r={r}: " + "  ".join(f"{k} {v['mean']:.3f} ({fmt_p(v['minus_exact'])})" for k, v in row.items() if k != "spurious_minus_magnitude")
          + (f"  spurious - magnitude {fmt_p(row['spurious_minus_magnitude'])}" if "spurious_minus_magnitude" in row else ""))
for name in ("cfsim_fp017d", "cfsim_mag06d"):
    if os.path.exists(f"{M}/lbf8_{name}_s100.json"):
        NUM["lbf_dose_matched"][name] = dict(summary(lbf(name, 8)), diag=inj_diag(name))
        dg = inj_diag(name)
        print(f"  {name}: food {summary(lbf(name, 8))['mean']:.3f}  realised r all {dg['diag_inj_rel2']['all']:.2f} "
              f"(first quarter {dg['diag_inj_rel2']['first_q']:.2f}, last {dg['diag_inj_rel2']['last_q']:.2f}), "
              f"spurious rate {dg['diag_inj_fp_rate']['all']:.4f}")


# ---------------------------------------------------------------- gradient alignment (a), 20u, chunk bootstrap CIs
def ana(stem, disc):
    d = json.load(open(f"{S}/gram_{stem}_dual_{disc}_analysis.json"))
    b = d["boot_full"]
    return dict(team_gae=d["point"]["team_gae"], lrd_gae=d["point"]["lrd_gae"], diff=d["point_minus_team_gae"]["lrd_gae"],
                ci=b["lrd_gae"]["minus_team_gae_ci"], oracle_diff=d["point_minus_team_gae"]["oracle"],
                oracle_ci=b["oracle"]["minus_team_gae_ci"], agree=d["ref_agreement"])


grad = {}
for disc in ("gl", "gamma"):
    for c, step in ((1, "5M"), (2, "7.5M"), (3, "10M")):
        for s in (0, 1):
            grad[(disc, step, f"actor {s + 1}")] = ana(f"team20_s{s}_c{c}", disc)
        if c == 2:
            for s in (0, 1):
                grad[(disc, step, f"actor {s + 3}")] = ana(f"fullteam20_s{s}_c2", disc)
NUM["grad_a"] = {"|".join(k): v for k, v in grad.items()}
print("gradient check (a): align(LRD+GAE) - align(team GAE), 20u, chunk bootstrap 95% CI")
for k, v in grad.items():
    print(f"  {k}: team {v['team_gae']:.3f} lrd {v['lrd_gae']:.3f} diff {v['diff']:+.3f} [{v['ci'][0]:+.3f}, {v['ci'][1]:+.3f}]"
          f"  oracle diff {v['oracle_diff']:+.3f}  ref agreement {v['agree']:.2f}")

# ---------------------------------------------------------------- variance decomposition across N (gl and gamma)
NUM["agent_var"] = {}
print("per-agent variance decomposition (c2, 16-env group gradients)")
for disc in ("gl", "gamma"):
    for n in (5, 10, 20):
        for sig in ("team_gae", "lrd_gae"):
            vals = []
            for s in (0, 1):
                a = json.load(open(f"{S}/gref_agentvar_team{n}_s{s}_c2.json"))[f"{sig}@{disc}"]["agent_var"]
                tv = a["sum_var"] + a["sum_cov"]
                vals.append(dict(sum_var=a["sum_var"], cov_ratio=a["cov_over_var"], mean_sq=a["mean_sq"], snr=a["mean_sq"] / tv))
            NUM["agent_var"][f"{disc}|{n}|{sig}"] = vals
            print(f"  {disc} {n}u {sig}: " + " / ".join(
                f"var {v['sum_var']:.2e} cov/var {v['cov_ratio']:+.3f} |Eg|^2 {v['mean_sq']:.1e} SNR {v['snr']:.1e}" for v in vals))

# ---------------------------------------------------------------- gradient check (b): full PPO update, retrained actors 3, 4
# checkpoints c1-c3 = updates 304, 456, 608 of 610; the annealed learning rate is then 0.50, 0.25 and 0.0033 of its initial value
def dtheta_boot(s, c, boot=2000, seed=0):
    """cos(update, reference) per signal and LRD - team, with 95% CIs from resampling batches and reference chunks jointly.
    The reference norm^2 is the distinct-chunk-pair U-statistic of the chunk-mean Gram (unbiased under the resampling);
    the projection of each update on the reference is the (weighted) mean of its dot products with the chunk means."""
    z = np.load(f"{S}/gref_fullteam20_s{s}_c{c}_dual_dtheta.npz")
    ref = np.load(f"{S}/ref_fullteam20_s{s}_c{c}.npz")
    rng, out = np.random.default_rng(seed), {}
    sq = z["sq"].astype(np.float64)  # (B, 4): team, lrd, team_mu0, lrd_mu0
    for disc in ("gamma", "gl"):
        R = ref[f"ref_chunks_{disc}"]
        R64 = np.asarray(R, np.float64)
        Gm = R64 @ R64.T
        dots = z[f"dots_{disc}"].astype(np.float64)  # (B, 4, C)
        B, _, C = dots.shape

        def stat(v, w):
            rr = (w @ Gm @ w - (w ** 2) @ np.diag(Gm)) / (w.sum() ** 2 - (w ** 2).sum())
            cos = (dots @ w / w.sum()) / np.sqrt(sq * rr)  # (B, 4)
            m = (v[:, None] * cos).sum(0) / v.sum()
            return np.array([m[0], m[1], m[1] - m[0], m[3] - m[2]])
        pt = stat(np.ones(B), np.ones(C))
        bs = np.array([stat(np.bincount(rng.integers(0, B, B), minlength=B).astype(float),
                            np.bincount(rng.integers(0, C, C), minlength=C).astype(float)) for _ in range(boot)])
        lo, hi = np.percentile(bs, [2.5, 97.5], 0)
        out[disc] = {k: dict(mean=float(pt[i]), lo=float(lo[i]), hi=float(hi[i]))
                     for i, k in enumerate(("team", "lrd", "lrd_minus_team", "lrd_minus_team_mu0"))}
    return out


NUM["dtheta"] = {}
print("gradient check (b): full PPO update (retrained actors 3 and 4)")
for c, step in ((1, "5M"), (2, "7.5M"), (3, "10M")):
    for s in (0, 1):
        d = json.load(open(f"{S}/gref_fullteam20_s{s}_c{c}_dual.json"))["dtheta"]
        d["lr_factor"] = 1.0 - (c + 1) * 152 / 610
        NUM["dtheta"][f"{step} actor {s + 3}"] = d
        d["boot"] = dtheta_boot(s, c)
        if c == 2:
            NUM["dtheta"][f"actor {s + 3}"] = d  # keys used before the 5M/10M runs
        e = d["eval"]
        print(f"  {step} actor {s + 3} (lr x{d['lr_factor']:.4f}, |dtheta| team {d['norm']['team_gae']:.3f}):"
              f" cos diff gamma {d['gamma']['cos_lrd_minus_team']:+.4f} +- {d['gamma']['cos_lrd_minus_team_hw']:.4f}"
              f" gl {d['gl']['cos_lrd_minus_team']:+.4f} +- {d['gl']['cos_lrd_minus_team_hw']:.4f}"
              f" | return lrd-team {e['lrd_minus_team']['undisc'][0]:+.4f} +- {e['lrd_minus_team']['undisc'][1]:.4f}"
              f" ({e['lrd_minus_team']['frac_pos_undisc']:.0%} pos) team-theta0 {e['team_minus_theta0']['undisc'][0]:+.4f}"
              f" +- {e['team_minus_theta0']['undisc'][1]:.4f} theta0 {e['mean']['theta0'][0]:.3f}")
        bt = d["boot"]
        print("      boot (batches x chunks): " + "  ".join(
            f"{dc} {k} {bt[dc][k]['mean']:+.4f} [{bt[dc][k]['lo']:+.4f}, {bt[dc][k]['hi']:+.4f}]"
            for dc in ("gamma", "gl") for k in ("team", "lrd", "lrd_minus_team")))

json.dump(NUM, open(f"{OUT}/generated/numbers.json", "w"), indent=1, default=float)

# ---------------------------------------------------------------- figures (dataviz reference palette, light mode, print)
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

C = dict(team="#2a78d6", lrd="#eb6834", oracle="#1baf7a")
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({"font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False, "font.family": "serif",
                     "pdf.fonttype": 42})

# Figure 1: SMAX win rate vs team size
fig, ax = plt.subplots(figsize=(3.3, 2.3))
Ns = [5, 10, 20, 30]
for k, lab in (("team", "team reward"), ("lrd", "LRD"), ("oracle", "damage reward")):
    m = [NUM["smax"][n][k]["mean"] for n in Ns]
    sd = [NUM["smax"][n][k]["sd"] for n in Ns]
    ax.errorbar(Ns, m, yerr=sd, color=C[k], lw=2, marker="o", ms=4, capsize=2, label=lab,
                mec="white", mew=0.8)
ax.set_xticks(Ns)
ax.set_xlabel("number of controlled units $N$")
ax.set_ylabel("final win rate")
ax.grid(axis="y", color=GRID, lw=0.6)
ax.legend(frameon=False, loc="lower left")
fig.tight_layout()
fig.savefig(f"{OUT}/figures/smax_win.pdf")
plt.close(fig)

# Figure 2: alignment gain per actor and checkpoint, two discounts
fig, axes = plt.subplots(1, 2, figsize=(3.5, 2.2), sharey=False)   # drawn at column width, so fonts print at size
for ax, disc, title in ((axes[0], "gamma", r"$\gamma = 0.99$"), (axes[1], "gl", r"$\gamma\lambda = 0.94$")):
    xs, labels = [], []
    pos = 0
    for step in ("5M", "7.5M", "10M"):
        actors = [k for k in grad if k[0] == disc and k[1] == step]
        for k in actors:
            v = grad[k]
            col = C["lrd"] if v["ci"][0] > 0 else INK2
            ax.errorbar([pos], [v["diff"]], yerr=[[v["diff"] - v["ci"][0]], [v["ci"][1] - v["diff"]]], fmt="o", color=col,
                        ms=4, capsize=2, lw=1.2, mfc=col if k[2] in ("actor 1", "actor 2") else "white")
            xs.append(pos)
            labels.append(k[2].replace("actor ", "a"))
            pos += 1
        pos += 0.8
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_xticks(xs)
    ax.set_xticklabels(labels, fontsize=5.5)
    ax.set_title(title, fontsize=8, color=INK, pad=4)
    ax.grid(axis="y", color=GRID, lw=0.6)
    for step, cx in zip(("5M", "7.5M", "10M"), (0.5, 3.8, 7.1)):
        ax.text(cx, -0.13, step, ha="center", va="top", fontsize=6.5, color=INK2, transform=ax.get_xaxis_transform())
axes[0].set_ylabel("alignment gain of LRD + GAE", fontsize=7)
fig.tight_layout()
fig.savefig(f"{OUT}/figures/align_gain.pdf")
plt.close(fig)

# Figure 3: signal-to-noise ratio of the group gradient with chunk-bootstrap CIs, 4 actors x 3 checkpoints x 3 team sizes,
# from paper/generated/agent_var_ci.json (written by paper/scripts/agent_var_ci.py, which must run first)
AV = json.load(open(f"{OUT}/generated/agent_var_ci.json"))
NUM["agent_var_ci"] = AV
fig, axes = plt.subplots(2, 3, figsize=(6.6, 3.6), sharex=True, sharey=True)
for r_, (disc, dname) in enumerate((("gl", r"$\gamma\lambda = 0.94$"), ("gamma", r"$\gamma = 0.99$"))):
    for c_, (ck, cname) in enumerate((("c1", "5M"), ("c2", "7.5M"), ("c3", "10M"))):
        ax = axes[r_, c_]
        for sig, col, name, off in (("team_gae", C["team"], "team GAE", -0.06), ("lrd_gae", C["lrd"], "LRD + GAE", 0.06)):
            for s_ in range(4):
                for n_ in (5, 10, 20):
                    rec = AV[f"{n_}|{s_}|{ck}|{disc}|{sig}"]
                    x_ = np.log2(n_) + off + (s_ - 1.5) * 0.025
                    ax.errorbar([x_], [rec["snr"]], yerr=[[rec["snr"] - rec["snr_ci"][0]], [rec["snr_ci"][1] - rec["snr"]]],
                                fmt="o", ms=2.2, color=col, elinewidth=0.7, capsize=0,
                                label=name if (s_ == 0 and n_ == 5 and r_ == 0 and c_ == 2) else None)
        ax.axhline(0, color=INK2, lw=0.6)
        ax.set_yscale("symlog", linthresh=1e-4, linscale=0.5)
        ax.set_xticks(np.log2([5, 10, 20]))
        ax.set_xticklabels(["5", "10", "20"])
        ax.grid(axis="y", color=GRID, lw=0.6)
        if r_ == 0:
            ax.set_title(f"{cname} steps", fontsize=8, color=INK, pad=4)
        if r_ == 1:
            ax.set_xlabel("$N$")
        if c_ == 0:
            ax.set_ylabel(f"SNR, {dname}")
axes[0, 2].legend(frameon=False, fontsize=6.5, loc="upper left")
fig.tight_layout()
fig.savefig(f"{OUT}/figures/agent_var.pdf")
plt.close(fig)

# Appendix figure: learning curves (win rate per update, training rollouts) for team / LRD / oracle split
fig, axes = plt.subplots(1, 4, figsize=(6.8, 1.9), sharey=True)
def curves(files):
    arrs = []
    for f in files:
        w = np.array(json.load(open(f))["metric"]["win_rate"], dtype=float)
        arrs.append(w.reshape(-1, w.shape[-1]))
    return np.concatenate(arrs)
for ax, n in zip(axes, (5, 10, 20, 30)):
    for k, lab in (("team", "team reward"), ("lrd", "LRD"), ("oracle", "damage reward")):
        w = curves(smax_files(k, n))
        steps = np.arange(1, w.shape[1] + 1) * 128 * 128 / 1e6
        mu, se = np.nanmean(w, 0), np.nanstd(w, 0, ddof=1) / np.sqrt(len(w))
        k_ = 10  # moving average over 10 updates for readability
        sm = lambda v: np.convolve(v, np.ones(k_) / k_, mode="valid")
        ax.plot(steps[k_ - 1:], sm(mu), color=C[k], lw=1.3, label=lab)
        ax.fill_between(steps[k_ - 1:], sm(mu - se), sm(mu + se), color=C[k], alpha=0.2, lw=0)
    ax.set_title(f"{n} units", fontsize=8, color=INK, pad=3)
    ax.set_xlabel("env. steps (M)")
    ax.grid(color=GRID, lw=0.6)
axes[0].set_ylabel("win rate")
axes[0].legend(frameon=False, fontsize=6, loc="lower right")
fig.tight_layout()
fig.savefig(f"{OUT}/figures/learning_curves.pdf")
plt.close(fig)
print("figures written to", f"{OUT}/figures")


# ================================================================ appendix D (additional SMAX results)
print("\n=== appendix D ===")
APP = {}
# LRD with the earlier reward-model budget (32 Adam steps per update), the setting of the beta ablation and the baselines
lrd32 = {n: per_seed([f"{S}/lrd_smacv2_{n}_units.json", f"{S}/q_lrd{n}_s4.json"]) for n in (5, 10, 20)}
lrd32[30] = per_seed([f"{S}/q_lrd30_s{s}.json" for s in (0, 2, 4, 6)])
APP["lrd32"] = {n: summary(v) for n, v in lrd32.items()}
print("LRD (32 RM steps): " + "  ".join(f"{n}u {summary(v)['mean']:.3f}" for n, v in lrd32.items()))
for k in ("dr", "lidr"):
    for n in (5, 10, 20):
        p = paired(lrd32[n], smax[n][k + "32"])
        APP[f"lrd32_minus_{k}_{n}"] = p
        print(f"  LRD32 - {k} {n}u: {fmt_p(p)}")
# beta ablation (seeds 0-3; 30u beta=1 has 8 seeds)
print("beta ablation (32 RM steps)")
for n in (5, 10, 20, 30):
    row = {"gated": lrd32[n]}
    if n == 30:
        row["beta1"] = per_seed([f"{S}/q_lrd30_beta1_s{s}.json" for s in (0, 2, 4, 6)])
        row["beta05"] = per_seed([f"{S}/q_lrd30_beta05_s{s}.json" for s in range(8)])  # added 11/27 (one seed per file)
    else:
        row["beta1"] = per_seed([f"{S}/q_lrd{n}_beta1.json"])
        row["beta05"] = per_seed([f"{S}/q_lrd{n}_beta05.json"])
    APP[f"beta_{n}"] = {}
    for k, v in row.items():
        ks = sorted(set(v) & set(row["beta1"]))  # compare on the seeds every variant has
        APP[f"beta_{n}"][k] = float(np.mean([v[s] for s in ks]))
    for k in ("beta1", "beta05"):
        if k in row:
            APP[f"beta_{n}"][f"{k}_minus_gated"] = paired(row[k], row["gated"])
    print(f"  {n}u: " + "  ".join(f"{k} {v:.3f}" for k, v in APP[f'beta_{n}'].items() if not isinstance(v, dict))
          + "".join(f"  {k}: {fmt_p(v)}" for k, v in APP[f'beta_{n}'].items() if isinstance(v, dict)))
# R^2 gate added to the counterfactual baselines
print("R^2 gate on baselines (32 RM steps)")
for k, kg in (("dr", "drg"), ("lidr", "lidrg")):
    for n in (5, 10, 20):
        fs = [f"{S}/q_{kg}20_s{s}.json" for s in (0, 2, 4, 6)] if n == 20 else [f"{S}/q_{kg}{n}_s{s}.json" for s in (0, 4)]
        g = per_seed(fs)
        APP[f"gate_{k}_{n}"] = dict(nogate=summary(smax[n][k + "32"])["mean"], gate=summary(g)["mean"],
                                    gate_effect=paired(g, smax[n][k + "32"]), gate_minus_team=paired(g, smax[n]["team"]),
                                    lrd32_minus_gate=paired(lrd32[n], g))
        a = APP[f"gate_{k}_{n}"]
        print(f"  {k} {n}u: {a['nogate']:.3f} -> {a['gate']:.3f}  effect {fmt_p(a['gate_effect'])}  gate-team {fmt_p(a['gate_minus_team'])}"
              f"  LRD32-gate {fmt_p(a['lrd32_minus_gate'])}")
# PQN-VDN (greedy test win rate, 4 seeds, JaxMARL defaults)
# PQN-VDN greedy test win rate, 8 seeds (5/10/20u: seeds 0-3 in one file plus reruns; 30u: one seed per process, 9 GiB each)
_pqn_files = {5: ["pqn_smacv2_5_units.json", "pqn_smacv2_5_units_s47.json"],
              10: ["pqn_smacv2_10_units.json", "pqn_smacv2_10_units_s47.json"],
              20: ["pqn_smacv2_20_units.json", "pqn_smacv2_20_units_s45.json", "pqn_smacv2_20_units_s67.json"],
              30: [f"pqn_smacv2_30_units_s{s}.json" for s in range(8)]}
_pqn = {}
for n, fs in _pqn_files.items():
    _o = {}
    for f in fs:
        _d = json.load(open(f"{S}/{f}"))
        _o.update({int(k): float(v) for k, v in zip(_d["args"]["seeds"], _d["final_test"])})
    _pqn[n] = _o
APP["pqn"] = {n: float(np.mean(list(v.values()))) for n, v in _pqn.items()}
APP["pqn_n"] = {n: len(v) for n, v in _pqn.items()}
APP["pqn_minus_team"] = {n: paired(_pqn[n], per_seed(smax_files("team", n))) for n in _pqn}
print("PQN-VDN test (8 seeds): " + "  ".join(f"{n}u {v:.3f}" for n, v in APP["pqn"].items()))
print("PQN-VDN - team (by seed): " + "  ".join(f"{n}u {fmt_p(p)}" for n, p in APP["pqn_minus_team"].items()))
# QMIX greedy test win rate (JaxMARL defaults, buffer 512 / batch 16, inputs normalised), one seed per file, added 11/28;
# a size enters only once its files exist (30u seeds 1-2 were rerun after an out-of-memory failure)
_qmix = {}
for n in (5, 10, 20, 30):
    _o = {}
    for s in range(4):
        f = f"{S}/qmix_b512b16ws_smacv2_{n}_units_s{s}.json"
        if os.path.exists(f):
            _d = json.load(open(f))
            _o.update({int(k): float(v) for k, v in zip(_d["args"]["seeds"], _d["final_test"])})
    if _o:
        _qmix[n] = _o
APP["qmix"] = {n: float(np.mean(list(v.values()))) for n, v in _qmix.items()}
APP["qmix_n"] = {n: len(v) for n, v in _qmix.items()}
APP["qmix_seeds"] = {n: [v[k] for k in sorted(v)] for n, v in _qmix.items()}
print("QMIX test: " + "  ".join(f"{n}u {v:.3f} (n={APP['qmix_n'][n]}: "
                                + ", ".join(f"{x:.3f}" for x in APP["qmix_seeds"][n]) + ")" for n, v in APP["qmix"].items()))
# plain (all attackers) oracle and the shuffled-attribution control, 4 seeds
_plain_extra = lambda n: [f for f in (f"{S}/rev_oracle{n}_s{s}.json" for s in range(4, 8)) if os.path.exists(f)]  # seeds 4-7, 11/28
APP["oracle_plain"] = {n: summary(per_seed([f"{S}/oracle_smacv2_{n}_units.json"] + _plain_extra(n)))["mean"] for n in (5, 10, 20)}
APP["oracle_plain"][30] = summary(per_seed([f"{S}/q_oracle30_s{s}.json" for s in (0, 2)] + _plain_extra(30)))["mean"]
APP["oracle_plain_n"] = {n: len(_plain_extra(n)) + 4 for n in (5, 10, 20, 30)}
APP["oracle_shuffled_20"] = summary(per_seed([f"{S}/oracle_shuffled_smacv2_20_units.json"]))["mean"]
# all four sizes of the shuffled control (Table S12); 5/10/30u have one seed per file, added 11/28
APP["oracle_shuffled"] = {n: summary(per_seed([f"{S}/oracle_shuffled_smacv2_{n}_units_s{s}.json" for s in range(4)]))["mean"]
                          for n in (5, 10, 30)}
APP["oracle_shuffled"][20] = APP["oracle_shuffled_20"]
print("shuffled control: " + "  ".join(f"{n}u {APP['oracle_shuffled'][n]:.4f}" for n in (5, 10, 20, 30)))
print("plain oracle: " + "  ".join(f"{n}u {v:.3f}" for n, v in APP["oracle_plain"].items()) + f"  shuffled 20u {APP['oracle_shuffled_20']:.3f}")
# offline decomposer: held-out correlation with the refined oracle split
print("offline decomposer (corr with refined oracle, held out)")
for n in (5, 10, 20):
    d = json.load(open(f"{S}/decomp_{n}u_refined.json"))
    APP[f"decomp_{n}"] = {k: d[k]["corr_oracle"] for k in ("a_team", "a_oracle", "bp0_team", "bp0_oracle", "jshap")}
    APP[f"decomp_{n}"]["a_team_r2"] = d["a_team"]["team_r2"]
    print(f"  {n}u: " + "  ".join(f"{k} {v:.3f}" for k, v in APP[f'decomp_{n}'].items()))
# Mirage-style variance decomposition, components pooled over two actors
print("Mirage decomposition (pooled over 2 actors x 256 states)")
for disc in ("gl", "g"):
    for n in (5, 10, 20, 30):
        for c in (1, 3):
            ms = [json.load(open(f"{S}/mirage_q_ckteam{n}_s{s}_c{c}_e64.json" if n != 30 else  # 256 states per actor (11/27 rerun)
                                 f"{S}/rev_mirage_q_ckteamB30_s{s}_s{s}_c{c}_e64.json")) for s in (0, 1)]
            t = {k: np.mean([m[f"team_{disc}"][k] for m in ms]) for k in ("v_own", "v_oth", "v_eps")}
            o = {k: np.mean([m[f"oracle_{disc}"][k] for m in ms]) for k in ("v_own", "v_oth", "v_eps")}
            frac = t["v_oth"] / (t["v_own"] + t["v_oth"] + t["v_eps"])
            snr_s, snr_l = t["v_own"] / (t["v_oth"] + t["v_eps"]), t["v_own"] / t["v_eps"]
            snr_o = o["v_own"] / (o["v_oth"] + o["v_eps"])
            APP[f"mirage_{disc}_{n}_c{c}"] = dict(frac_loo=frac, snr_state=snr_s, snr_loo=snr_l, snr_oracle=snr_o,
                                                  own_share=t["v_own"] / t["v_eps"])
            print(f"  {disc} {n}u c{c}: LOO removes {frac:.1%}  own action {t['v_own'] / (t['v_own'] + t['v_oth'] + t['v_eps']):.1%}  SNR {snr_s:.4f} -> {snr_l:.4f} (x{snr_l / snr_s:.2f})"
                  f"  oracle SNR {snr_o:.4f} (x{snr_o / snr_s:.1f})")
# MPE reward-model R^2 per team size (mean over the last quarter of training, 8 seeds; tab:mpe)
print("MPE reward-model R^2 (last quarter)")
for n in (3, 6, 12, 24):
    r2 = np.concatenate([np.asarray(json.load(open(f))["metric"]["diag_rm_r2"]) for f in (f"{M}/spread{n}_lrd.json", f"{M}/spread{n}_lrd_s4.json")])
    lq = r2[:, -(r2.shape[1] // 4):].mean(1)
    APP[f"mpe_r2_{n}"] = dict(mean=float(lq.mean()), lo=float(lq.min()), hi=float(lq.max()), n=int(len(lq)))
    print(f"  N={n}: R^2 {lq.mean():.3f} [{lq.min():.3f}, {lq.max():.3f}]")
# MPE beta = 1 at N = 12, 24 (seeds 0-3, 32 RM steps)
print("MPE beta=1 vs R^2 gate")
for n in (12, 24):
    b1 = per_seed([f"{M}/spread{n}_lrd_b1.0.json"], MPE_DIV)
    gt = per_seed([f"{M}/spread{n}_lrd.json"], MPE_DIV)
    tm = per_seed([f"{M}/spread{n}_team.json"], MPE_DIV)
    APP[f"mpe_beta1_{n}"] = dict(beta1=summary(b1), gated=summary({s: gt[s] for s in b1}), team=summary({s: tm[s] for s in b1}),
                                 b1_minus_team=paired(b1, tm), b1_minus_gated=paired(b1, gt))
    a = APP[f"mpe_beta1_{n}"]
    print(f"  N={n}: beta1 {a['beta1']['mean']:.2f} gated {a['gated']['mean']:.2f} team {a['team']['mean']:.2f}"
          f"  b1-team {fmt_p(a['b1_minus_team'])}  b1-gated {fmt_p(a['b1_minus_gated'])}")
# alignment relative to the exact per-agent counterfactual Q^pi (gamma*lambda objective, 7.5M, actors trained at 5/10/20u)
print("alignment relative to cf_q (gl, c2)")
for n in (5, 10, 20):
    for s in (0, 1):
        g = json.load(open(f"{S}/gref_team{n}_s{s}_c2.json"))
        al = lambda k: g[k]["align"] if isinstance(g[k], dict) else g[k]
        rel = {k: al(k) / al("cf_q") for k in ("team_mc", "team_gae", "lrd", "lrd_gae", "oracle", "team_q")}
        APP[f"relcf_{n}_s{s}"] = dict(rel, cf_abs=al("cf_q"), agree=g["ref_agreement"])
        print(f"  {n}u actor {s + 1}: " + "  ".join(f"{k} {v:.2f}" for k, v in rel.items())
              + f"  cf_q abs {al('cf_q'):.3f}  ref agreement {g['ref_agreement']:.2f}")
NUM["appendix"] = APP
json.dump(NUM, open(f"{OUT}/generated/numbers.json", "w"), indent=1, default=float)


# ================================================================ appendix E and LBF credit diagnostics (N=8, 3M steps)
print("\n=== LBF credit diagnostics (end of training = last quarter of updates) ===")


def last_q(f, k):
    v = np.array(json.load(open(f))["metric"][k], dtype=float)[0]
    return float(np.nanmean(v[-(len(v) // 4):]))


DG = {}
for name, files in (("lrd", [f"{M}/lbf8_dg_lrd_s{s}.json" for s in (0, 1, 2)]),
                    ("entity", [f"{M}/lbf8_dg_ent.json", f"{M}/lbf8_dg_ent_s1.json", f"{M}/lbf8_dg_ent_s2.json"]),
                    ("entity_gate", [f"{M}/lbf8_dg_ev.json", f"{M}/lbf8_dg_ev_s1.json", f"{M}/lbf8_dg_ev_s2.json"])):
    sc = [last_q(f, "diag_tr_spec_corr") for f in files]
    mz = [last_q(f, "diag_tr_mass_z") for f in files]
    DG[name] = dict(spec_corr=sc, mass_z=mz, spec_corr_mean=float(np.mean(sc)), mass_z_mean=float(np.mean(mz)))
    print(f"  3 seeds {name}: spec corr {np.round(sc, 3)} mean {np.mean(sc):.3f}  mass ratio {np.round(mz, 2)} mean {np.mean(mz):.2f}")
ENS = {}
for name, f in (("entity", "lbf8_dg_ent.json"), ("entity_gate", "lbf8_dg_ev.json"), ("ens_z1", "lbf8_dg_ensz1.json"),
                ("ens_tau01", "lbf8_dg_enstau01.json")):
    p = f"{M}/{f}"
    row = dict(final=json.load(open(p))["final"][0], spec_corr=last_q(p, "diag_tr_spec_corr"), mass_z=last_q(p, "diag_tr_mass_z"))
    if "ens" in name:
        row.update(keep_nz=last_q(p, "diag_keep_nz"), keep_z=last_q(p, "diag_keep_z"))
    ENS[name] = row
    print(f"  seed 0 {name}: " + "  ".join(f"{k} {v:.3f}" for k, v in row.items()))
NUM["lbf_diag"] = DG
NUM["ensemble_diag"] = ENS
json.dump(NUM, open(f"{OUT}/generated/numbers.json", "w"), indent=1, default=float)


# ================================================================ alignment decomposition (eq. 2) with U-statistic bootstrap
print("\n=== alignment decomposition, 20u actors 1-4 at 7.5M ===")


def chunk_sum(M, g, axis):
    return M.reshape(M.shape[0] // g, g, *M.shape[1:]).sum(1) if axis == 0 else M.reshape(M.shape[0], M.shape[1] // g, g).sum(2)


DEC = {}
rng_d = np.random.default_rng(0)
for actor, stem in (("1", "team20_s0_c2"), ("2", "team20_s1_c2"), ("3", "fullteam20_s0_c2"), ("4", "fullteam20_s1_c2")):
    for disc in ("gamma", "gl"):
        d = np.load(f"{S}/gram_{stem}_dual_{disc}.npz")
        g_, m_, n_ = int(d["groups_per_chunk"]), int(d["m"]), int(d["n_batch"])
        B_ = n_ // m_
        Rc = chunk_sum(chunk_sum(d["ref_gram"], g_, 0), g_, 1)
        Cr = Rc.shape[0]
        hA, hB = np.arange(Cr // 2), np.arange(Cr // 2, Cr)
        for x in ("team_gae", "lrd_gae"):
            G = d["gram_" + x]
            Cx = chunk_sum(d["cross_" + x], g_, 1)
            Ce = G.shape[0] // g_
            dG = np.diag(G)

            def est(ec, ra, rb):
                w = np.bincount(ec, minlength=Ce).repeat(g_).astype(float)
                K = w.sum()
                mm = (w @ G @ w - (w ** 2) @ dG) / (K ** 2 - (w ** 2).sum())  # distinct pairs of groups only
                Sg = (w @ dG) / K - mm
                a_ = np.bincount(ra, minlength=Cr).astype(float)
                b_ = np.bincount(rb, minlength=Cr).astype(float)
                rr = a_ @ Rc @ b_ / (a_.sum() * g_ * b_.sum() * g_)
                num = (w @ Cx @ a_ / (K * a_.sum() * g_) + w @ Cx @ b_ / (K * b_.sum() * g_)) / 2
                snr = mm / Sg
                nf = np.sqrt(max(B_ * snr, 0.0) / (1 + B_ * snr))
                return mm, snr, num / np.sqrt((mm + Sg / B_) * rr), nf, (num / np.sqrt(mm * rr) if mm > 0 else np.nan)

            pt = est(np.arange(Ce), hA, hB)
            bs = np.array([est(rng_d.integers(0, Ce, Ce), rng_d.choice(hA, len(hA)), rng_d.choice(hB, len(hB))) for _ in range(2000)])
            lo, hi = np.nanpercentile(bs, [2.5, 97.5], 0)
            row = dict(mm=pt[0], mm_ci=[lo[0], hi[0]], snr=pt[1], snr_ci=[lo[1], hi[1]], align=pt[2], align_ci=[lo[2], hi[2]],
                       nf=pt[3], nf_hi=float(np.sqrt(B_ * max(hi[1], 0) / (1 + B_ * max(hi[1], 0)))), cos=pt[4], cos_ci=[lo[4], hi[4]],
                       p_mm_le0=float(np.mean(bs[:, 0] <= 0)))
            DEC[f"{actor}|{disc}|{x}"] = row
            print(f"  actor {actor} {disc:5s} {x:8s}: |mu|^2 {pt[0]:+.1e} [{lo[0]:+.1e}, {hi[0]:+.1e}]  SNR {pt[1]:+.1e} [{lo[1]:+.1e}, {hi[1]:+.1e}]"
                  f"  align {pt[2]:+.3f} [{lo[2]:+.3f}, {hi[2]:+.3f}]  noise factor {pt[3]:.3f} (upper {row['nf_hi']:.3f})"
                  f"  cos(mu, g*) {pt[4]:+.2f} [{lo[4]:+.2f}, {hi[4]:+.2f}]")
NUM["align_decomp"] = DEC
json.dump(NUM, open(f"{OUT}/generated/numbers.json", "w"), indent=1, default=float)

# ---------------------------------------------------------------- additions 11/25: GPAE, PRD-MAPPO-shared checks, LBF credit doses
print("GPAE (ours: 8 seeds; official settings: 4 seeds)")
ADD = {}


def _team_lrd(n):
    if n == 30:
        return per_seed([f"{S}/q_team30_s{s}.json" for s in (0, 2, 4, 6)]), per_seed([f"{S}/q_lrdu30_s{s}.json" for s in (0, 2, 4, 6)])
    return per_seed([f"{S}/scale_smacv2_{n}_units_1e7.json", f"{S}/q_team{n}_s4.json"]), per_seed([f"{S}/q_lrdu{n}_s{s}.json" for s in (0, 4)])


for n in (5, 10, 20, 30):
    team, lrd = _team_lrd(n)
    g = per_seed([f"{S}/q_gpae{n}_s{s}.json" for s in range(8)])
    row = dict(gpae=summary(g), gpae_minus_team=paired(g, team), lrd_minus_gpae=paired(lrd, g))
    if n in (5, 10, 20):
        to, go = (per_seed([f"{S}/q_{k}{n}_s{s}.json" for s in range(4)]) for k in ("teamoff", "gpaeoff"))
        row.update(team_official=summary(to), gpae_official=summary(go), official_gpae_minus_team=paired(go, to),
                   official_team_minus_ours=paired(to, team))
    ADD[f"gpae_{n}"] = row
    print(f"  {n}u: GPAE {row['gpae']['mean']:.3f}  GPAE-team {fmt_p(row['gpae_minus_team'])}  LRD-GPAE {fmt_p(row['lrd_minus_gpae'])}"
          + (f"  | official: team {row['team_official']['mean']:.3f} GPAE {row['gpae_official']['mean']:.3f} "
             f"GPAE-team {fmt_p(row['official_gpae_minus_team'])} team(off)-team(ours) {fmt_p(row['official_team_minus_ours'])}" if n < 30 else ""))

print("PRD-MAPPO-shared on the SMAX versions of the original paper's SMAClite maps (5 seeds)")
for mp in ("5m_vs_6m", "10m_vs_11m", "3s5z"):
    v = {k: per_seed([f"{S}/q_prdorig_{mp}_{k}_s{s}.json" for s in range(5)]) for k in ("team", "td")}
    v["prd"] = per_seed([f"{S}/q_prdsorig_{mp}_s{s}.json" for s in range(5)])  # weights rescaled to sum to N
    row = {k: summary(x) for k, x in v.items()}
    row.update(prd_minus_team=paired(v["prd"], v["team"]), prd_minus_nosplit=paired(v["prd"], v["td"]), nosplit_minus_team=paired(v["td"], v["team"]))
    ADD[f"prdorig_{mp}"] = row
    print(f"  {mp}: team {row['team']['mean']:.3f} no-split {row['td']['mean']:.3f} PRD {row['prd']['mean']:.3f}  "
          f"PRD-team {fmt_p(row['prd_minus_team'])}  PRD-no split {fmt_p(row['prd_minus_nosplit'])}")

print("PRD-MAPPO-shared in LBF (8 seeds)")
for n in (8, 16):
    if n == 8:
        prd, none = (per_seed([f"{M}/lbf8_{k}_s100_{h}.json" for h in "ab"]) for k in ("prds", "prdnone"))
    else:
        prd, none = (per_seed([f"{M}/lbf16_{k}_s100_s{s}.json" for s in range(8)]) for k in ("prds", "prdnone"))
    team = lbf("team", n)
    row = dict(team=summary(team), nosplit=summary(none), prd=summary(prd), prd_minus_nosplit=paired(prd, none),
               nosplit_minus_team=paired(none, team), prd_minus_team=paired(prd, team))
    ADD[f"lbf_prd_{n}"] = row
    print(f"  N={n}: team {row['team']['mean']:.3f} no-split {row['nosplit']['mean']:.3f} PRD {row['prd']['mean']:.3f}  "
          f"PRD-no split {fmt_p(row['prd_minus_nosplit'])}  no split-team {fmt_p(row['nosplit_minus_team'])}")

print("LBF credit doses in the units of the injection experiment (cfdiag4, 8 seeds, last quarter, per-seed median over updates)")
for k in ("lrd", "cfent", "cfentevr"):
    mt = {}
    for h in "ab":
        d = json.load(open(f"{M}/lbf8_cfdiag4_{k}_s100_{h}.json"))["metric"]
        for key in ("diag_dose_spur_ag", "diag_dose_mag_ag", "diag_dose_spur", "diag_tr_mass_z", "diag_tr_mass_z_exact"):
            mt.setdefault(key, []).extend(d[key])
    q = len(mt["diag_dose_spur_ag"][0]) // 4
    med = {key: np.median(np.asarray(v)[:, -q:], 1) for key, v in mt.items()}
    ADD[f"dose_{k}"] = {key: dict(median=float(np.median(v)), lo=float(v.min()), hi=float(v.max())) for key, v in med.items()}
    print(f"  {k:9s}: spurious {np.median(med['diag_dose_spur_ag']):.2f} [{med['diag_dose_spur_ag'].min():.2f}, {med['diag_dose_spur_ag'].max():.2f}]"
          f"  magnitude {np.median(med['diag_dose_mag_ag']):.2f} [{med['diag_dose_mag_ag'].min():.2f}, {med['diag_dose_mag_ag'].max():.2f}]"
          f"  mass ratio {np.median(med['diag_tr_mass_z']):.2f} (exact {np.median(med['diag_tr_mass_z_exact']):.2f})")

print("Entity counterfactual without the safeguard: reward-model deaths (last-quarter R^2 < 0.01)")
dead = {}
for lab, files in (("main", [f"{M}/lbf8_cfent_s100.json"]), ("repeat", [f"{M}/lbf8_cfdiag4_cfent_s100_{h}.json" for h in "ab"]),
                   ("new_seeds", [f"{M}/lbf8_cfent_s100_x8{h}.json" for h in "ab"])):
    r2 = np.concatenate([np.asarray(json.load(open(f))["metric"]["diag_rm_r2"]) for f in files])
    fin = np.concatenate([np.asarray(json.load(open(f))["final"]) for f in files])
    q = r2.shape[1] // 4
    dd = r2[:, -q:].mean(1) < 0.01
    dead[lab] = dict(dead=int(dd.sum()), n=int(len(dd)), alive_mean=float(fin[~dd].mean()), dead_range=[float(fin[dd].min()), float(fin[dd].max())] if dd.any() else None)
    print(f"  {lab}: {dd.sum()}/{len(dd)} dead; alive mean {fin[~dd].mean():.3f}" + (f"; dead {fin[dd].min():.2f}-{fin[dd].max():.2f}" if dd.any() else ""))
ADD["entity_deaths"] = dead

# batch-size and actor/critic split tests, smacv2_20_units, 610 updates, 8 seeds each (section 3, "The bottleneck is the actor's
# gradient"); conditions are separate runs, so the bootstrap resamples seeds independently per condition
print("Batch-size and split tests at 20 units (8 seeds; bootstrap over seeds)")
bt = {"e128": per_seed(smax_files("team", 20)),
      "e256": per_seed([f"{S}/batch_smacv2_20_units_e256.json"] + [f"{S}/batch_smacv2_20_units_e256_s{s}.json" for s in range(4, 8)]),
      "e512": per_seed([f"{S}/batch_smacv2_20_units_e512.json"] + [f"{S}/batch_smacv2_20_units_e512_s{s}.json" for s in range(2, 8)]),
      "actor025": per_seed([f"{S}/split_smacv2_20_units_actor025.json"] + [f"{S}/split_smacv2_20_units_actor025_s{s}.json" for s in range(2, 8)]),
      "critic025": per_seed([f"{S}/split_smacv2_20_units_critic025.json"] + [f"{S}/split_smacv2_20_units_critic025_s{s}.json" for s in range(2, 8)])}
_rng = np.random.default_rng(0)
_bs = {k: (lambda v: v[_rng.integers(0, len(v), (20000, len(v)))].mean(1))(np.array(list(v.values()))) for k, v in bt.items()}
_ci = lambda a: [float(x) for x in np.percentile(a, [2.5, 97.5])]
BT = {k: dict(summary(v), ci=_ci(_bs[k])) for k, v in bt.items()}
BT["gain512"] = dict(mean=BT["e512"]["mean"] - BT["e128"]["mean"], ci=_ci(_bs["e512"] - _bs["e128"]))
for k in ("actor025", "critic025"):
    BT[f"kept_{k}"] = dict(mean=(BT[k]["mean"] - BT["e128"]["mean"]) / BT["gain512"]["mean"],
                           ci=_ci((_bs[k] - _bs["e128"]) / (_bs["e512"] - _bs["e128"])))
for k in bt:
    print(f"  {k}: {BT[k]['mean']:.3f} [{BT[k]['ci'][0]:.3f}, {BT[k]['ci'][1]:.3f}] (n={BT[k]['n']})")
print(f"  512 - 128: {BT['gain512']['mean']:+.3f} [{BT['gain512']['ci'][0]:+.3f}, {BT['gain512']['ci'][1]:+.3f}]; gain kept with "
      + "; ".join(f"{k} {BT['kept_' + k]['mean']:.2f} [{BT['kept_' + k]['ci'][0]:.2f}, {BT['kept_' + k]['ci'][1]:.2f}]" for k in ("actor025", "critic025")))
# LRD at 256 and 512 environments (8 seeds each) and the refined oracle at 512 (4 seeds), 20 units, 610 updates
lb = {"e128": per_seed(smax_files("lrd", 20)),
      "e256": per_seed([f"{S}/batchlrd_smacv2_20_units_e256_s{s}.json" for s in range(8)]),
      "e512": per_seed([f"{S}/batchlrd_smacv2_20_units_e512_s{s}.json" for s in range(8)])}
ob = {"e128": per_seed(smax_files("oracle", 20)),
      "e256": per_seed([f"{S}/batchora_smacv2_20_units_e256_s{s}.json" for s in range(4)]),  # added 11/27 to fill tab:batch
      "e512": per_seed([f"{S}/batchora_smacv2_20_units_e512_s{s}.json" for s in range(4)])}
BT["lrd"] = {k: summary(v) for k, v in lb.items()}
BT["oracle"] = {k: summary(v) for k, v in ob.items()}
BT["lrd_minus_team"] = {k: paired(lb[k], bt[k]) for k in lb}
_gain = {k: {s: lb[k][s] - bt[k][s] for s in set(lb[k]) & set(bt[k])} for k in lb}
BT["gain128_minus_gain512"] = paired(_gain["e128"], _gain["e512"])
BT["lrd128_minus_team512"] = paired(lb["e128"], bt["e512"])
BT["oracle256_minus_lrd256"] = paired(ob["e256"], lb["e256"])
BT["oracle512_minus_lrd512"] = paired(ob["e512"], lb["e512"])
BT["oracle512_minus_team512"] = paired(ob["e512"], bt["e512"])
for k in lb:
    d = BT["lrd_minus_team"][k]
    print(f"  LRD {k}: {BT['lrd'][k]['mean']:.3f}; LRD - team {d['mean']:+.3f} [{d['lo']:+.3f}, {d['hi']:+.3f}] ({d['pos']}/{d['n']})")
for k in ("gain128_minus_gain512", "lrd128_minus_team512", "oracle256_minus_lrd256", "oracle512_minus_lrd512", "oracle512_minus_team512"):
    d = BT[k]; print(f"  {k}: {d['mean']:+.3f} [{d['lo']:+.3f}, {d['hi']:+.3f}] ({d['pos']}/{d['n']})")
ADD["batch_split"] = BT
# evaluation-mode win rate: final actors of the checkpoint reruns (seeds 0-3), 1,024 fresh episodes each from
# evaluation keys disjoint from training (runs/smax/eval_policy.py), stochastic and greedy; LRD - team paired by seed
print("Evaluation-mode win rate (4 seeds, 1,024 episodes per actor)")
def _ev(f):
    out = {}
    for p_, v in json.load(open(f"{S}/{f}"))["results"].items():
        out[int(os.path.basename(p_).split("_c3")[0].split("_s")[-1])] = (v["stochastic"]["win"], v["greedy"]["win"])
    return out
EV, _tr, _evx = {}, [], []
for n in (5, 10, 20, 30):
    te, le = _ev(f"eval_team{n}.json"), _ev(f"eval_lrd{n}.json")
    tt = per_seed([f for f in [f"{S}/q_ckteam{n}.json"] + [f"{S}/q_ckteamB{n}_s{s}.json" for s in range(4)] if os.path.exists(f)])
    tl = per_seed([f"{S}/q_cklrd{n}_s{s}.json" for s in range(4)])
    row = {}
    for i, m in enumerate(("stochastic", "greedy")):
        a, b = {k: v[i] for k, v in le.items()}, {k: v[i] for k, v in te.items()}
        row[m] = dict(team=float(np.mean(list(b.values()))), lrd=float(np.mean(list(a.values()))), diff=paired(a, b))
    row["train"] = dict(team=float(np.mean([tt[k] for k in te])), lrd=float(np.mean([tl[k] for k in le])), diff=paired(tl, tt))
    _tr += [tt[k] for k in te] + [tl[k] for k in le]; _evx += [te[k][0] for k in te] + [le[k][0] for k in le]
    EV[n] = row
    print(f"  {n:2d}u " + "  ".join(f"{m}: team {r['team']:.3f} LRD {r['lrd']:.3f} diff {r['diff']['mean']:+.3f} "
                                   f"[{r['diff']['lo']:+.3f}, {r['diff']['hi']:+.3f}] ({r['diff']['pos']}/{r['diff']['n']})" for m, r in row.items()))
_tr, _evx = np.array(_tr), np.array(_evx)
EV["train_vs_stochastic"] = dict(corr=float(np.corrcoef(_tr, _evx)[0, 1]), mean_abs=float(np.abs(_tr - _evx).mean()),
                                 max_abs=float(np.abs(_tr - _evx).max()), n=len(_tr))
print(f"  training vs evaluation (stochastic): corr {EV['train_vs_stochastic']['corr']:.3f}, mean |diff| "
      f"{EV['train_vs_stochastic']['mean_abs']:.3f}, max {EV['train_vs_stochastic']['max_abs']:.3f} (n={len(_tr)})")
ADD["eval_mode"] = EV
NUM["additions_1125"] = ADD
json.dump(NUM, open(f"{OUT}/generated/numbers.json", "w"), indent=1, default=float)
