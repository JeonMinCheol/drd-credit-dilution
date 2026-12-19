"""Runs of the methods whose learning rate the 12-16/17 tuning changed."""
import glob
import os
import re

_SMAX = {"stas1": "stas1", "q_gpae": "gpae", "q_lidru": "lidr", "q_dru": "dr", "prds": "prds"}
RULES = [  # (pattern on the file name, replacement; a replacement with * is globbed)
    (r"stas1_(\d+)u_s(\d+)\.json", r"tl_\1u_stas1_s\2.json"),                     # SMAX, 1e-3
    (r"q_gpae(\d+)_s(\d+)\.json", r"tl_\1u_gpae_s\2.json"),                       # SMAX, 5e-4
    (r"q_lidru(\d+)_s(\d+)\.json", r"tl_\1u_lidr_s\2.json"),                      # SMAX, 1e-3
    (r"q_dru(\d+)_s(\d+)\.json", r"tl_\1u_dr_s\2.json"),                          # SMAX, 5e-4
    (r"prds(\d+)_s(\d+)\.json", r"tl_\1u_prds_s\2.json"),                         # SMAX, 1e-3
    (r"fin_lbf(\d+)_s(\d+)\.json", r"tl_lbf\1_drd_s\2.json"),                     # LBF DRD, 2.5e-4
    (r"lbf(\d+)_gpae_s100_s(\d+)\.json", r"tl_lbf\1_gpae_s\2.json"),              # LBF GPAE, 2.5e-4
    (r"fin_abl_(actc|so|pb|ippo)_lbf24_s(\d+)\.json", r"tl_abl_\1_lbf24_s\2.json"),  # LBF ablations with DRD
    (r"fin_raw_lbf(\d+)_s(\d+)\.json", r"tl_raw_lbf\1_s\2.json"),                 # LBF DRD with absolute coordinates
    (r"tn_lbf24_(t0|t25|t50|t75|n)_rep_s(\d+)\.json", r"tl_sens_lbf24_\1_s\2.json"),  # LBF decay start
    (r"spread(\d+)_(team|stas1|gpae|lidr|dr)(_s\w+)?\.json", r"tl_mpe\1_\2_s*.json"),  # MPE, several seeds per file
    (r"ippo_team_mpe24_s\w+\.json", r"tl_abl_ippoteam_mpe24_s*.json"),            # MPE IPPO critic, team reward
    (r"tn_mpe24_team_s\w+\.json", r"tl_sens_mpe24_team_s*.json"),                 # MPE team reference of the decay figure
]


def swap(files):
    out = []
    for f in files:
        d, b = os.path.split(f)
        for pat, rep in RULES:
            if re.fullmatch(pat, b):
                new = os.path.join(d, re.sub(pat, rep, b))
                new = sorted(glob.glob(new)) if "*" in new else [new]
                assert new and all(os.path.exists(x) for x in new), (f, new)
                out += [x for x in new if x not in out]
                break
        else:
            out.append(f)
    return out


if __name__ == "__main__":  # self-check on the result folders
    R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "runs")
    S, M = f"{R}/smax/results", f"{R}/mpe/results"
    b = lambda fs: [os.path.basename(x) for x in swap(fs)]  # noqa: E731
    assert b([f"{S}/stas1_30u_s3.json", f"{S}/fin_30u_s3.json"]) == ["tl_30u_stas1_s3.json", "fin_30u_s3.json"]
    assert b([f"{M}/spread32_team_s0123.json", f"{M}/spread32_team_s4567.json"]) == ["tl_mpe32_team_s0123.json", "tl_mpe32_team_s4567.json"]
    assert b([f"{M}/spread6_team.json", f"{M}/spread6_team_s4.json"]) == ["tl_mpe6_team_s01234567.json"]
    assert b([f"{M}/spread32_prds_s0123.json", f"{M}/fin_mpe32_s0.json", f"{M}/lbf32_team_s100.json"]) == \
        ["spread32_prds_s0123.json", "fin_mpe32_s0.json", "lbf32_team_s100.json"]   # PRD in MPE, DRD and the team reward in LBF stay
    assert b([f"{M}/lbf8_gpae_s100_s5.json", f"{M}/fin_lbf8_s5.json"]) == ["tl_lbf8_gpae_s5.json", "tl_lbf8_drd_s5.json"]
    print("ok")
