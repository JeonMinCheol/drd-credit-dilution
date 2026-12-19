"""Section 4.2 with uncertainty: per-agent gradient decomposition for 4 team-reward actors x 3 checkpoints x 3 team sizes,
with chunk-bootstrap 95% CIs (agent_gram.py), plus the policy entropy of each actor at its checkpoint.

Actors: s0, s1 (q_ckteam{N}) and s2, s3 (q_ckteamB{N}); checkpoints c1/c2/c3 = 5M/7.5M/10M steps.
Files: results/gram_av_<tag>_* and, for 5/10 units s0/s1 at c2, results/gram_<tag>_dual_* ('dual' jobs).
Identity used for the split of the SNR (cross-agent covariance ~ 0):
  SNR = ||sum_i mu_i||^2 / tr Var(g) ~= rho * N * (m / v),  m = mean_i ||mu_i||^2, v = mean_i tr Var(g_i)
so m / v (per-agent SNR) and rho are scale-free, and the SNR change with N splits into N, rho and m / v.
usage: python paper/scripts/agent_var_ci.py -> paper/generated/agent_var_ci.json
"""
import os as _os
_ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", ".."))  # repository root
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from agent_gram import load, stats  # noqa: E402

S = f"{_ROOT}/runs/smax/results"
# REP=1 (12-07): the re-measurement with the reward of the KBS Eq. (2) at beta = 1 (gref_smax.py --rep, files gram_av_<tag>_rep_*)
REP = os.environ.get("REP") == "1"
OUT = f"{_ROOT}/paper/generated/agent_var_ci" + ("_rep" if REP else "") + ".json"
BOOT = 2000
STEPS = {"c1": "5M", "c2": "7.5M", "c3": "10M"}


def stem(n, s, c):
    if REP:
        return f"{S}/gram_av_team{n}_s{s}_{c}_rep" if s in (0, 1) and n != 30 else f"{S}/gram_av_teamB{n}_s{s}_{c}_rep"
    if s in (0, 1):
        tag = f"team{n}_s{s}_{c}"
        return f"{S}/gram_av_{tag}" if os.path.exists(f"{S}/gram_av_{tag}_gl.npz") else f"{S}/gram_{tag}_dual"
    return f"{S}/gram_av_teamB{n}_s{s}_{c}"


def entropy(n, s, c):
    f = f"{S}/q_ckteam{n}.json" if s in (0, 1) and n != 30 else f"{S}/q_ckteamB{n}_s{s}.json"  # q_ckteam{n}.json holds seeds 0 and 1; 30 units: q_ckteamB30_s0-3
    if not os.path.exists(f):
        return None
    d = json.load(open(f))
    ent = np.asarray(d["metric"]["diag_ent"])
    ent = ent.reshape(-1, ent.shape[-1])[list(d["args"]["seeds"]).index(s)]
    u = {"c1": 304, "c2": 456, "c3": 608}[c]  # update index of the checkpoint (ckpt-every 152)
    return float(np.mean(ent[max(0, u - 10):u]))


rng = np.random.default_rng(0)
res = {}
for n in (5, 10, 20, 30):
    for s in (0, 1, 2, 3):
        for c in ("c1", "c2", "c3"):
            st = stem(n, s, c)
            if not os.path.exists(f"{st}_gl.npz"):
                print("missing", st)
                continue
            for disc in ("gamma", "gl"):
                for sig in ("team_gae", "lrd_gae"):
                    d = load(st, disc, sig)
                    pt = stats(d, np.ones(d["C"]))
                    bs = [stats(d, np.bincount(rng.integers(0, d["C"], d["C"]), minlength=d["C"]).astype(float)) for _ in range(BOOT)]
                    rec = {}
                    for k in ("snr", "cov_ratio", "rho", "mean_sq", "agent_mean_sq", "sum_var"):
                        rec[k] = float(pt[k])
                        rec[k + "_ci"] = [float(x) for x in np.nanpercentile([b[k] for b in bs], [2.5, 97.5])]
                    rec["agent_snr"] = float(pt["agent_mean_sq"] / pt["sum_var"])
                    rec["agent_snr_ci"] = [float(x) for x in np.nanpercentile([b["agent_mean_sq"] / b["sum_var"] for b in bs], [2.5, 97.5])]
                    rec["p_mean_le0"] = float(np.mean([b["mean_sq"] <= 0 for b in bs]))
                    rec["p_agent_mean_le0"] = float(np.mean([b["agent_mean_sq"] <= 0 for b in bs]))
                    rec["chunks"] = int(d["C"])
                    res[f"{n}|{s}|{c}|{disc}|{sig}"] = rec
            res[f"{n}|{s}|{c}|entropy"] = entropy(n, s, c)
            print(n, s, c, "done", flush=True)
os.makedirs(os.path.dirname(OUT), exist_ok=True)
json.dump(res, open(OUT, "w"), indent=1)
print("saved", OUT)
