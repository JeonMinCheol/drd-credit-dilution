"""Per-update reward-model cost in SMAX for DRD (additive MLP on each agent's own input) and the official STAS port used in
the paper (runs/stas_official.py, one temporal layer), with the shapes of one training update (NUM_STEPS x NUM_ENVS) and the
settings of the training runs: DRD fits 128 Adam steps on the full batch (RM_NORM objective) and then splits the batch;
STAS fits 128 Adam steps on random minibatches of 32 environments in train mode (dropout, fresh coalitions) and then gives
every agent its output on the whole batch in eval mode (mappo_fed.py, SHAP branch). Random inputs: cost does not depend on
values. Times exclude compilation (one untimed call), then the median of REPS timed calls with block_until_ready.
Both models are timed in the same process on the same GPU so the two columns of the cost table are comparable.
usage: CUDA_VISIBLE_DEVICES=<idle gpu> python rev_rm_cost_stas.py --out results/rev_rm_cost_stas.json
"""
import argparse
import gc
import json
import os
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np
import optax
import yaml
from flax.training.train_state import TrainState

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import mappo_fed as fed  # noqa: E402
from stas_official import STASOfficial, episode_pos_mask  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--maps", nargs="+", default=[f"smacv2_{n}_units" for n in (5, 10, 20, 30)])
p.add_argument("--reps", type=int, default=3)
p.add_argument("--rm-steps", type=int, default=128)
p.add_argument("--stas-mb", type=int, default=32)
p.add_argument("--stas-layers", type=int, default=1)
p.add_argument("--one-call", action="store_true", help="STAS computes its sampled coalitions in one call (same function, faster)")
p.add_argument("--out", required=True)
args = p.parse_args()
cfg = yaml.safe_load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "mappo_homogenous_rnn_smax.yaml")))
T, E = cfg["NUM_STEPS"], cfg["NUM_ENVS"]
nparams = lambda t: int(sum(np.prod(x.shape) for x in jax.tree.leaves(t)))


def timed(f, *a):
    jax.block_until_ready(f(*a))  # compile
    ts = []
    for _ in range(args.reps):
        t0 = time.time()
        jax.block_until_ready(f(*a))
        ts.append(time.time() - t0)
    return float(np.median(ts))


res = json.load(open(args.out)) if os.path.exists(args.out) else {}
res.update({"args": vars(args), "device": str(jax.devices()[0]), "T": T, "E": E})
for mp in args.maps:
    env = fed.HeuristicEnemySMAX(scenario=fed.map_name_to_scenario(mp), **cfg["ENV_KWARGS"])
    N, A, F = env.num_agents, env.action_space(env.agents[0]).n, env.observation_space(env.agents[0]).shape[0]
    k = jax.random.split(jax.random.PRNGKey(0), 8)
    obs = jax.random.uniform(k[0], (T, N * E, F))
    act = jax.random.randint(k[1], (T, N * E), 0, A)
    r = jax.random.normal(k[2], (T, E)) * 0.05
    nt = jnp.ones((T, E))
    sst = jnp.var(r)
    row = dict(N=N, A=A, obs_dim=F)

    # DRD: d_i = f(o_i, a_i); sum_i d_i fitted to the team reward on the full batch, then the split of the batch
    drd = fed.RewardNet()
    x = jnp.concatenate([obs, jax.nn.one_hot(act, A)], -1)
    st = TrainState.create(apply_fn=drd.apply, params=drd.init(k[3], x[:1, :1]), tx=optax.adam(1e-3))
    # data are passed as arguments, not closed over: closed-over arrays become constants outside XLA's preallocated pool

    @jax.jit
    def fit_drd(st, x, r, nt):
        loss = lambda p_: (jnp.square(drd.apply(p_, x).reshape(T, N, E).sum(1) - r) * nt).sum() / nt.sum() / jnp.var(r)
        return jax.lax.scan(lambda s, _: (s.apply_gradients(grads=jax.grad(loss)(s.params)), None), st, None, args.rm_steps)[0]
    row.update(drd_params=nparams(st.params), drd_fit_s=timed(fit_drd, st, x, r, nt))
    row["drd_split_s"] = timed(jax.jit(lambda p_, x: drd.apply(p_, x)), st.params, x)
    row["drd_total_s"] = row["drd_fit_s"] + row["drd_split_s"]
    del x, st, fit_drd
    jax.clear_caches(); gc.collect()

    # STAS (official port), as in mappo_fed.py: inputs (E, N, T, F), random episode ends (mean length ~50 steps)
    o_s = obs.reshape(T, N, E, F).transpose(2, 1, 0, 3)
    a_s = act.reshape(T, N, E).transpose(2, 1, 0).astype(jnp.int32)
    done = jax.random.bernoulli(k[4], 1.0 / 50, (T, E))
    pos_s, tm_s = episode_pos_mask(done, T)
    net = STASOfficial(N, A, layers=args.stas_layers, max_len=T, one_call=args.one_call)
    keys = {"params": k[5], "coalition": jax.random.fold_in(k[5], 1), "dropout": jax.random.fold_in(k[5], 2)}
    prm = net.init(keys, o_s[:1, :, :2], a_s[:1, :, :2], pos_s[:1, :2], tm_s[:1, :2, :2])
    st = TrainState.create(apply_fn=net.apply, params=prm, tx=optax.chain(optax.add_decayed_weights(1e-5), optax.adam(5e-4)))
    MB = min(args.stas_mb, E)
    zt = (o_s, a_s, pos_s, tm_s, r.T, nt.T)

    @jax.jit
    def fit_stas(st, key, zt):
        def step(c, _):
            s, kk = c
            kk, kp, k1, k2 = jax.random.split(kk, 4)
            z = jax.tree.map(lambda v: v[jax.random.permutation(kp, E)[:MB]], zt)
            lf = lambda p_: (jnp.square(net.apply(p_, *z[:4], train=True, rngs={"coalition": k1, "dropout": k2}).sum(1) - z[4])
                             * z[5]).sum() / jnp.maximum(z[5].sum(), 1.0) / jnp.var(zt[4])
            return (s.apply_gradients(grads=jax.grad(lf)(s.params)), kk), None
        return jax.lax.scan(step, (st, key), None, args.rm_steps)[0][0]
    row.update(stas_params=nparams(st.params), stas_layers=args.stas_layers, stas_minibatch_envs=MB)
    try:
        row["stas_fit_s"] = timed(fit_stas, st, k[6], zt)
    except Exception as ex:  # record and go on, as for the joint model in rev_rm_cost.py
        row["stas_fit_s"], row["stas_fit_error"] = None, str(ex)[:200]
    jax.clear_caches(); gc.collect()
    for K in (1, 2, 4, 8, 16):  # environment chunks for the eval pass (memory only), as RM_MICRO in training
        ck = lambda v: v.reshape((K, E // K) + v.shape[1:])
        zs = (ck(o_s), ck(a_s), ck(pos_s), ck(tm_s))

        @jax.jit
        def split_stas(p_, key, zs):
            return jax.lax.map(lambda z: net.apply(p_, *z[:4], train=False, rngs={"coalition": z[4]}), zs + (jax.random.split(key, K),))
        try:
            row["stas_split_s"], row["stas_split_chunks"] = timed(split_stas, st.params, k[7], zs), K
            break
        except Exception as ex:
            row.setdefault("stas_split_errors", []).append(f"chunks {K}: {str(ex)[:120]}")
            jax.clear_caches(); gc.collect()
    if row.get("stas_fit_s") is not None and row.get("stas_split_s") is not None:
        row["stas_total_s"] = row["stas_fit_s"] + row["stas_split_s"]
        row["stas_over_drd"] = row["stas_total_s"] / row["drd_total_s"]
    res[mp] = row
    print(mp, json.dumps(row), flush=True)
    json.dump(res, open(args.out, "w"), indent=1)
    del st, prm, zt
    jax.clear_caches(); gc.collect()
