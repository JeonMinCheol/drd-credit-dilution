"""Values of Table 2."""
import json
import os

import numpy as np

S = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "runs", "smax", "results")


def per_seed(files):
    """seed -> final win rate, over result files that each hold one or more seeds (as in paper_numbers.py)."""
    out = {}
    for f in files:
        d = json.load(open(f"{S}/{f}"))
        fin = d["final"] if isinstance(d["final"], list) else [d["final"]]
        out.update({int(s): float(v) for s, v in zip(d["args"]["seeds"], fin)})
    return out


ROWS = {
    "Team reward, 128": ["scale_smacv2_20_units_1e7.json", "q_team20_s4.json"],
    "Team reward, 512": ["batch_smacv2_20_units_e512.json"] + [f"batch_smacv2_20_units_e512_s{s}.json" for s in range(2, 8)],
    "512, actor loss on 128": ["split_smacv2_20_units_actor025.json"] + [f"split_smacv2_20_units_actor025_s{s}.json" for s in range(2, 8)],
    "512, critic loss on 128": ["split_smacv2_20_units_critic025.json"] + [f"split_smacv2_20_units_critic025_s{s}.json" for s in range(2, 8)],
    "Individual reward, 128": ["q_oraref20_s0.json"] + [f"rev_oraref20_s{s}.json" for s in range(4, 8)],
    "Shuffled, 128": ["oracle_shuffled_smacv2_20_units.json"],
}
print("(a) Win rate at 20 units")
for name, files in ROWS.items():
    v = np.array(list(per_seed(files).values()))
    print(f"  {name}: {v.mean():.3f} +- {v.std(ddof=1):.3f} ({len(v)} seeds)")

print("(b) Share of each agent's return variance (teammates' actions, own action)")
for n in (5, 10, 20, 30):
    for c, steps in ((1, "5M"), (3, "10M")):
        ms = [json.load(open(f"{S}/mirage_q_ckteam{n}_s{s}_c{c}_e64.json" if n != 30 else
                             f"{S}/rev_mirage_q_ckteamB30_s{s}_s{s}_c{c}_e64.json")) for s in (0, 1)]
        t = {k: np.mean([m["team_gl"][k] for m in ms]) for k in ("v_own", "v_oth", "v_eps")}
        tot = sum(t.values())
        print(f"  N={n:2d} {steps:>3s}: {t['v_oth'] / tot:.1%}  {t['v_own'] / tot:.1%}")
