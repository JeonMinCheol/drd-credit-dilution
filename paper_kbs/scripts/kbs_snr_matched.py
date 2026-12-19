"""Review."""
import csv, json, os, sys
import numpy as np
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
S = os.path.join(D, "..", "runs", "smax", "results")
sys.path.insert(0, os.path.join(D, "..", "paper", "scripts"))
from rev1127_dilution_rule import glm_log  # noqa: E402
NS, CK = (5, 10, 20, 30), {"c1": 0.5, "c2": 0.75, "c3": 1.0}
WR = {}
for n in NS:
    runs = ([(json.load(open(f"{S}/q_ckteam{n}.json")), [0, 1])] if n != 30 else
            [(json.load(open(f"{S}/q_ckteamB{n}_s{s}.json")), [s]) for s in (0, 1)]) + [(json.load(open(f"{S}/q_ckteamB{n}_s{s}.json")), [s]) for s in (2, 3)]
    for d, seeds in runs:
        w = np.array(d["metric"]["win_rate"], float).reshape(len(seeds), -1)
        U = w.shape[1]
        for i, s in enumerate(seeds):
            for c, f in CK.items():
                k = int(round(f * U)); WR[(n, s, c)] = float(np.nanmean(w[i, max(0, k - 20):k]))
R = {(r["signal"], int(r["N"]), int(r["actor"]), r["checkpoint"], r["discount"]): float(r["snr"]) for r in csv.DictReader(open(f"{D}/figdata/panel_a_snr_raw.csv"))}
for n in NS:
    print(f"win rate N={n}: " + "  ".join(f"{c}:{np.mean([WR[(n, s, c)] for s in range(4)]):.2f}[{min(WR[(n, s, c)] for s in range(4)):.2f},{max(WR[(n, s, c)] for s in range(4)):.2f}]" for c in CK))
MN = (5, 10, 20)   # 30-unit actors reach at most 0.64 by 10M, below every other size's range: no matched cells there
lo = max(min(WR[k] for k in WR if k[0] == n) for n in MN); hi = min(max(WR[k] for k in WR if k[0] == n) for n in MN)
print(f"shared win-rate range: [{lo:.2f}, {hi:.2f}]")
cells = [(n, s, c) for n in NS for s in range(4) for c in CK]
for sig in ("team_gae", "lrd_gae"):
    for disc in ("gamma", "gl"):
        def fit(cs, cov):
            y = np.array([R[(sig, n, s, c, disc)] for n, s, c in cs])
            X = np.array([([1.0, WR[(n, s, c)]] if cov == "wr" else [1.0 * (c == k) for k in CK]) + [np.log(n)] for n, s, c in cs])
            if cov != "wr":
                X = X[:, [i for i in range(X.shape[1] - 1) if X[:, i].any()] + [X.shape[1] - 1]]
            return glm_log(y, X)[-1]
        sub = [x for x in cells if x[0] in MN and lo <= WR[x] <= hi]
        nsz = {n: sum(x[0] == n for x in sub) for n in MN}
        print(f"{sig:8s} {disc:5s} slope: checkpoints {fit(cells, 'ck'):+.2f} | win-rate covariate {fit(cells, 'wr'):+.2f} | matched cells {fit(sub, 'ck'):+.2f} (cells per N {nsz})")

# checkpoints with nearly equal win rate across sizes: 5 units at 5M, 10 at 7.5M, 20 at 10M (0.72 / 0.71 / 0.69)
MATCH = {5: "c1", 10: "c2", 20: "c3"}
print("matched checkpoints", {n: f"{MATCH[n]} wr {np.mean([WR[(n, s, MATCH[n])] for s in range(4)]):.2f}" for n in MATCH})
for sig in ("team_gae", "lrd_gae"):
    for disc in ("gamma", "gl"):
        cs = [(n, s, MATCH[n]) for n in MATCH for s in range(4)]
        y = np.array([R[(sig, n, s, c, disc)] for n, s, c in cs]); X = np.array([[1.0, np.log(n)] for n, s, c in cs])
        b = glm_log(y, X)[-1]
        loo = [glm_log(np.delete(y, i), np.delete(X, i, 0))[-1] for i in range(len(y))]
        means = {n: np.mean([R[(sig, n, s, MATCH[n], disc)] for s in range(4)]) * 1e3 for n in MATCH}
        print(f"{sig:8s} {disc:5s} matched slope {b:+.2f} leave-one-actor-out [{min(loo):+.2f}, {max(loo):+.2f}]  mean SNR x1e-3 " +
              " ".join(f"N{n}:{v:.2f}" for n, v in means.items()))
