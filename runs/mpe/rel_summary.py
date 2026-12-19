"""LBF with the relational input in the actor and critic of the team reward, GPAE, PRD-MAPPO-shared and DRD (--actor-feat bin --critic-feat bin) against the main-table runs.
Default = the runs of Table 3 (paper_kbs/scripts/kbs_tab_main.py; DRD's reward model reads the relational input in both). Rel = seeds 0-7 at each
method's tuned learning rate (DRD and GPAE 2.5e-4, team and PRD 2e-3). Collection rate, mean +- s.d. over seeds; DRD - method paired by seed.
usage (in runs/mpe): python rel_summary.py  ->  rel_summary.json"""
import glob
import json
import os

import numpy as np

M = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "mpe", "results")


def per_seed(pattern):
    out = {}
    for f in sorted(glob.glob(f"{M}/{pattern}")):
        if not f.endswith(".json"):
            continue
        d = json.load(open(f))
        fin = d["final"] if isinstance(d["final"], list) else [d["final"]]
        sd = d["args"]["seeds"] if isinstance(d["args"]["seeds"], list) else [d["args"]["seeds"]]
        out.update({int(s): float(v) for s, v in zip(sd, fin)})
    return out


DEFAULT = {"team": "lbf{n}_team_s100*", "drd": "tl_lbf{n}_drd_s[0-7].json", "gpae": "tl_lbf{n}_gpae_s[0-7].json", "prd": "lbf{n}_prds_s100*"}
REL = {"team": "lbf{n}_rel_team_s[0-7].json", "drd": "tl_lbf{n}_rel_drd_s[0-7].json", "gpae": "tl_lbf{n}_rel_gpae_s[0-7].json",
       "prd": "lbf{n}_rel_prds_s[0-7].json"}

if __name__ == "__main__":
    out = {}
    for n in (8, 16, 24, 32):
        row = {}
        for setting, pats in (("default", DEFAULT), ("rel", REL)):
            sc = {k: per_seed(p.format(n=n)) for k, p in pats.items()}
            assert all(len(v) == 8 for v in sc.values()), (n, setting, {k: len(v) for k, v in sc.items()})
            for k, v in sc.items():
                x = np.array(list(v.values()))
                row[f"{setting}_{k}"] = [float(x.mean()), float(x.std(ddof=1))]
                if k != "drd" and sorted(v) == sorted(sc["drd"]):  # same seeds: paired difference
                    dlt = np.array([sc["drd"][s] - v[s] for s in sorted(v)])
                    row[f"{setting}_drd_minus_{k}"] = [float(dlt.mean()), float(dlt.std(ddof=1))]
        out[n] = row
        f = lambda k: f"{100 * row[k][0]:5.1f}±{100 * row[k][1]:4.1f}"
        print(f"N={n:2d} | default team {f('default_team')} drd {f('default_drd')} gpae {f('default_gpae')} prd {f('default_prd')}"
              f" | rel team {f('rel_team')} drd {f('rel_drd')} gpae {f('rel_gpae')} prd {f('rel_prd')}"
              f" | rel drd-team {f('rel_drd_minus_team')} drd-gpae {f('rel_drd_minus_gpae')} drd-prd {f('rel_drd_minus_prd')}")
    json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "rel_summary.json"), "w"), indent=1)
