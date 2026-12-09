"""Shrink one frozen-actor diagnostic run to files small enough for git (12-07): the gram npz (~100 MB) and the update-replay
npz (~380 MB) stay on the node that ran them.
  1. gram_analysis.py on <stem>_{gl,gamma}.npz -> <stem>_{gl,gamma}_analysis.json (alignment with chunk-bootstrap CIs, Fig. 5)
  2. <stem>_small.npz: the chunk-level reference Gram per discount (block mean of ref_gram over the groups of each chunk, equal
     to R R^T of the --save-ref chunk means) and, with --dtheta, the small arrays of the update replay (dots_*, sq, eval_returns)
usage: python diag_reduce.py results/gram_fullteam20_s0_c1_dual_rep [--dtheta results/gref_fullteam20_s0_c1_dual_rep_dtheta.npz]
"""
import argparse
import os
import subprocess
import sys

import numpy as np

p = argparse.ArgumentParser()
p.add_argument("stem")
p.add_argument("--dtheta", default="")
p.add_argument("--skip-analysis", action="store_true")
a = p.parse_args()
here = os.path.dirname(os.path.abspath(__file__))
out = {}
for disc in ("gl", "gamma"):
    g = np.load(f"{a.stem}_{disc}.npz")
    rg = g["ref_gram"].astype(np.float64)
    G = int(g["groups_per_chunk"])
    C = rg.shape[0] // G
    out[f"Gm_{disc}"] = rg.reshape(C, G, C, G).mean((1, 3))
    del rg
    if not a.skip_analysis:
        subprocess.run([sys.executable, os.path.join(here, "gram_analysis.py"), f"{a.stem}_{disc}.npz",
                        "--out", f"{a.stem}_{disc}_analysis.json"], check=True)
if a.dtheta:
    z = np.load(a.dtheta)
    for k in ("dots_gamma", "dots_gl", "sq", "eval_returns"):
        out[k] = z[k]
    assert out["dots_gl"].shape[-1] == out["Gm_gl"].shape[0], "reference chunks differ between the gram and the update replay"
np.savez(f"{a.stem}_small.npz", **out)
print("saved", f"{a.stem}_small.npz", {k: v.shape for k, v in out.items()})
