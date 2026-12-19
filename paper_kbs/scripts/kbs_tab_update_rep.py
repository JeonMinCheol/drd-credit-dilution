"""Table 6 of the KBS manuscript."""
import json
import os
import re
import sys

import numpy as np
from scipy.stats import t as tdist

D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
S = os.path.join(D, "..", "runs", "smax", "results")
OLD = "--old" in sys.argv
P = os.path.join(D, "backup_k5/prose_1204/floats/tab_update.tex" if OLD else "floats/tab_update.tex")
TQ = tdist.ppf(0.975, 127)


def load(s, c):
    if not OLD:
        z = np.load(f"{S}/gram_fullteam20_s{s}_c{c}_dual_rep_small.npz")
        return z, z, json.load(open(f"{S}/gref_fullteam20_s{s}_c{c}_dual_rep.json"))
    z, ref = np.load(f"{S}/gref_fullteam20_s{s}_c{c}_dual_dtheta.npz"), np.load(f"{S}/ref_fullteam20_s{s}_c{c}.npz")
    Gm = {f"Gm_{d}": (lambda R: R @ R.T)(np.asarray(ref[f"ref_chunks_{d}"], np.float64)) for d in ("gamma", "gl")}
    return z, Gm, json.load(open(f"{S}/gref_fullteam20_s{s}_c{c}_dual.json"))


def dtheta_boot(z, G, boot=2000, seed=0):  # as paper_numbers.py, returning (point, s.d. of the replicates) of DRD - team
    rng, out = np.random.default_rng(seed), {}
    sq = z["sq"].astype(np.float64)
    for disc in ("gamma", "gl"):
        Gm, dots = G[f"Gm_{disc}"], z[f"dots_{disc}"].astype(np.float64)
        B, _, C = dots.shape
        assert Gm.shape == (C, C)

        def stat(v, w):
            rr = (w @ Gm @ w - (w ** 2) @ np.diag(Gm)) / (w.sum() ** 2 - (w ** 2).sum())
            cos = (dots @ w / w.sum()) / np.sqrt(sq * rr)
            m = (v[:, None] * cos).sum(0) / v.sum()
            return m[1] - m[0]
        pt = stat(np.ones(B), np.ones(C))
        bs = np.array([stat(np.bincount(rng.integers(0, B, B), minlength=B).astype(float),
                            np.bincount(rng.integers(0, C, C), minlength=C).astype(float)) for _ in range(boot)])
        assert np.isfinite(bs).all(), (disc, "non-finite bootstrap replicate")
        out[disc] = (pt, bs.std(ddof=1))
    return out


ROW = re.compile(r"^(\s*(5M|7\.5M|10M)?\s*&\s*([34])\s*&)(.*)\\\\\s*$")
lines, step, worst = open(P).read().split("\n"), None, 0.0
for i, l in enumerate(lines):
    m = ROW.match(l)
    if not m:
        continue
    step = m.group(2) or step
    actor, cells = int(m.group(3)), [x.strip() for x in m.group(4).split("&")]   # lr, |dtheta|, 4 value cells
    s, c = actor - 3, {"5M": 1, "7.5M": 2, "10M": 3}[step]
    z, G, js = load(s, c)
    ev = js["dtheta"]["eval"]
    er = z["eval_returns"][..., 0].astype(np.float64)  # (128 batches, theta0/team/DRD/team_mu0/DRD_mu0), undiscounted
    bt = dtheta_boot(z, G)
    vals = [(*bt["gamma"], 1e2, 3), (*bt["gl"], 1e2, 3)]   # 12-08: three decimals in Table 6
    for key, (a, b) in (("team_minus_theta0", (1, 0)), ("lrd_minus_team", (2, 1))):
        mu, hw = ev[key]["undisc"]
        d = er[:, a] - er[:, b]  # the json half width is the t interval over the 128 batches
        assert abs(d.mean() - mu) < 1e-9 and abs(TQ * d.std(ddof=1) / np.sqrt(len(d)) - hw) < 1e-9, (step, actor, key)
        vals.append((mu, hw / TQ, 1e3, 3))
    new = [f"${k * mu:+.{dec}f} \\pm {k * se:.{dec}f}$" for mu, se, k, dec in vals]
    lr, norm = 1.0 - (c + 1) * 152 / 610, js["dtheta"]["norm"]["team_gae"]  # c1-c3 = updates 304/456/608 of 610
    print(f"  {step:4s} actor {actor}: lr {lr:.4f} (printed {cells[0]})  |dtheta| {norm:.4f} (printed {cells[1]})  "
          + "  ".join(x.replace(" \\pm ", "+-").strip("$") for x in new) + f"   [printed: {' '.join(cells[2:])}]")
    if OLD:
        for x, printed in zip(new, cells[2:]):
            pm, ps = (float(v) for v in re.findall(r"[+-]?\d+\.\d+", printed))
            nm, ns = (float(v) for v in re.findall(r"[+-]?\d+\.\d+", x))
            worst = max(worst, abs(pm - nm), abs(ps - ns))
    else:
        lines[i] = m.group(1) + " " + " & ".join([f"{lr:.3f}", f"{norm:.3f}"] + new[2:]) + " \\\\"
if OLD:
    print(f"port check: largest difference from the printed old table {worst:.3f} ")
    assert worst < 1e-6, "port does not reproduce the old table"
else:
    open(P, "w").write("\n".join(lines))
    print("tab_update: filled")
