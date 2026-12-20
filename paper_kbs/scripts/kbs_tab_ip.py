"""Cosine between the expected gradients of DRD GAE and team GAE on the 5- and 10-unit frozen actors."""
import json
import os

D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
S = json.load(open(os.path.join(D, "..", "runs", "smax", "results", "gref_ip_summary.json")))["summary"]
cell = lambda k: "{:.3f} [{:.3f}, {:.3f}]".format(S[k]["cos_pooled"], *S[k]["cos_pooled_ci"])  # noqa: E731
rows = [f"    {n} units & {cell(f'{n}@gl')} & {cell(f'{n}@gamma')} \\\\" for n in (5, 10)]
open(f"{D}/floats/tab_app_ip.tex", "w").write("\n".join([
    "\\begin{table}[!htbp]", "  \\centering",
    "  \\caption{Cosine between the expected gradients of \\lrd{} GAE and team GAE on the frozen actors, pooled over the 4 actors and 3 checkpoints",
    "  of each team size, with 95\\% bootstrap intervals over the 4 training runs.}",
    "  \\label{tab:app-ip}", "  \\small", "  \\begin{tabular}{lcc}", "    \\toprule",
    "    Team size & $\\gamma\\lambda$ & $\\gamma$ \\\\", "    \\midrule"] + rows + ["    \\bottomrule", "  \\end{tabular}", "\\end{table}"]) + "\n")
print("\n".join(rows))
