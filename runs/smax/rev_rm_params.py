"""Parameter counts of the reward models of DRD, STAS, LIDR and Dr.Reinforce in SMAX. Builds each reward network exactly as mappo_fed.py initializes it for the training runs
(DRD: RewardNet on obs + one-hot action; LIDR: RewardNet(n_out = |A|) on world state + obs; Dr.Reinforce: JointRewardNet on
world state and joint action; STAS: STASOfficial with 1 layer, as in rev_rm_cost_stas.py) and counts its parameters. No
training and no timing, so it runs on CPU: JAX_PLATFORMS=cpu python rev_rm_params.py --out results/rev_rm_params.json.
Self-check: the DRD and STAS counts must equal those of rev_rm_cost_stas_64.json (Table S2)."""
import argparse
import json
import os
import sys

import jax
import jax.numpy as jnp
import numpy as np
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import mappo_fed as fed  # noqa: E402
from stas_official import STASOfficial, episode_pos_mask  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--maps", nargs="+", default=[f"smacv2_{n}_units" for n in (5, 10, 20, 30)])
p.add_argument("--out", required=True)
args = p.parse_args()
cfg = yaml.safe_load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "mappo_homogenous_rnn_smax.yaml")))
T = cfg["NUM_STEPS"]
nparams = lambda t: int(sum(np.prod(x.shape) for x in jax.tree.leaves(t)))  # noqa: E731
k = jax.random.PRNGKey(0)
res = {}
for mp in args.maps:
    raw = fed.HeuristicEnemySMAX(scenario=fed.map_name_to_scenario(mp), **cfg["ENV_KWARGS"])
    env = fed.SMAXWorldStateWrapper(raw, cfg["OBS_WITH_AGENT_ID"])
    N, A = env.num_agents, env.action_space(env.agents[0]).n
    F, W = env.observation_space(env.agents[0]).shape[0], env.world_state_size()
    row = dict(N=N, A=A, obs_dim=F, world_state=W)
    row["drd"] = nparams(fed.RewardNet().init(k, jnp.zeros((1, F + A))))
    row["lidr"] = nparams(fed.RewardNet(A).init(k, jnp.zeros((1, W + F))))
    row["dr"] = nparams(fed.JointRewardNet(N, A).init(k, jnp.zeros((1, W)), jnp.zeros((1, N), jnp.int32)))
    o, a = jnp.zeros((1, N, 2, raw.observation_space(raw.agents[0]).shape[0])), jnp.zeros((1, N, 2), jnp.int32)
    pos, tm = episode_pos_mask(jnp.zeros((2, 1)), 2)
    row["stas"] = nparams(STASOfficial(N, A, layers=1, max_len=T).init(
        {"params": k, "coalition": k, "dropout": k}, o, a, pos.T[:1] if pos.ndim == 2 else pos, tm[:1] if tm.ndim == 3 else tm))
    res[mp] = row
    print(mp, row, flush=True)
json.dump(res, open(args.out, "w"), indent=1)
ref = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "rev_rm_cost_stas_64.json")
if os.path.exists(ref):
    r64 = json.load(open(ref))
    for mp, row in res.items():
        if mp in r64:
            print(f"check {mp}: DRD {row['drd']} vs {r64[mp].get('drd_params')}, STAS {row['stas']} vs {r64[mp].get('stas_params')}")
