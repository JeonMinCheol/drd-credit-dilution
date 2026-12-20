"""Split the after-step variance of mirage_smax.py (v_eps = E Var[G | s, a]) by its source, with common random numbers.

. The continuation after the first joint action draws its randomness from three
separate key streams: the focal agent's later actions, its teammates' later actions, and the environment. For a state s, a first
joint action a drawn from the policy, and a focal alive agent i, M base draws of the three streams are made; for each source X,
R draws of X's stream with the other two held at the base draw give
  V_X  = E_base Var_X[G | s, a, other streams]   (the variance that X alone leaves, interactions included)
and M x R fresh draws of all three give V = Var[G | s, a]. V_own, V_oth and V_env need not sum to V; the rest is interaction.
Returns: team return (gamma and gamma*lambda discounts, as Table 2b) and the focal agent's return relabeled with beta = 1 and the
simulator-attributed shares (the oracle individual reward of mappo_fed), the relabeled return of Section 5.1 with d = Delta.
usage: python mirage_crn.py --map smacv2_20_units --params results/params/q_ckteam20_s0_c3.msgpack --out results/crn_team20_s0_c3.json
"""
import argparse
import json
import time

import flax
import jax
import jax.numpy as jnp
import numpy as np
import yaml

import mappo_fed as fed
from smax_masks import make_wrapper


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--map", required=True)
    p.add_argument("--params", required=True)
    p.add_argument("--envs", type=int, default=64, help="parallel episodes that supply snapshot states (as Table 2b)")
    p.add_argument("--times", type=int, nargs="+", default=[10, 20, 30, 40])
    p.add_argument("--F", type=int, default=4, help="focal agents per state, drawn among the alive agents")
    p.add_argument("--M", type=int, default=8, help="base draws of the three streams")
    p.add_argument("--R", type=int, default=4, help="draws of the varied stream per base draw")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    args = p.parse_args()

    config = yaml.safe_load(open("mappo_homogenous_rnn_smax.yaml"))
    config.update(MAP_NAME=args.map, FIX_OBS=True)
    raw = fed.HeuristicEnemySMAX(scenario=fed.map_name_to_scenario(args.map), **config["ENV_KWARGS"])
    env = make_wrapper("actnorm")(raw, config["OBS_WITH_AGENT_ID"])
    obs_norm = fed.make_obs_norm(raw, config)
    agents = env.agents
    N, A, nEn, nM = raw.num_allies, raw.action_space(agents[0]).n, raw.num_enemies, raw.num_movement_actions
    L, H = raw.max_steps, config["GRU_HIDDEN_DIM"]
    g, gl = config["GAMMA"], config["GAMMA"] * config["GAE_LAMBDA"]
    F, M, R = args.F, args.M, args.R

    net = fed.ActorRNN(A, config=config)
    obs_dim = raw.observation_space(agents[0]).shape[0]
    template = net.init(jax.random.PRNGKey(0), fed.ScannedRNN.initialize_carry(1, H),
                        (jnp.zeros((1, 1, obs_dim)), jnp.zeros((1, 1)), jnp.zeros((1, 1, A))))
    params = flax.serialization.from_bytes(template, open(args.params, "rb").read())

    def policy(h, obs, done, state):  # as mirage_smax.py
        o = obs_norm(jnp.stack([obs[a] for a in agents]))
        av = env.get_avail_actions(state)
        h, pi = net.apply(params, h, (o[None], done[None], jnp.stack([av[a] for a in agents])[None]))
        return h, pi.logits[0]

    def env_step(key, state, act):  # as mirage_smax.py
        s0 = state.state
        obs, st, rew, done, _ = env.step(key, state, {a: act[i] for i, a in enumerate(agents)})
        s1, r = st.state, rew[agents[0]]
        dmg = (s0.unit_health - s1.unit_health)[N:] / raw.unit_type_health[s0.unit_types[N:]]
        att = ((act - nM)[:, None] == jnp.arange(nEn)) & s0.unit_alive[:N, None]
        w = att * raw.unit_type_attacks[s0.unit_types[:N]][:, None]
        d = (w / jnp.maximum(w.sum(0, keepdims=True), 1e-8) * dmg[None]).sum(-1) / nEn
        term = done["__all__"]
        r_i = jnp.where(term, r, N * d + (r - d.sum()))
        return obs, st, r, r_i, term, jnp.stack([done[a] for a in agents])

    def rollout(state, h1, act0, i, keys):  # keys (3, 2): focal agent's actions, teammates' actions, environment
        k_own, k_oth, k_env = keys[0], keys[1], keys[2]
        k_env, ke = jax.random.split(k_env)
        obs, st, r, r_i, term, dn = env_step(ke, state, act0)
        G0 = jnp.stack([r, r, r_i[i], r_i[i]])
        is_i = jnp.arange(N) == i

        def body(c, t):
            st, obs, h, dn, alive, k_own, k_oth, k_env, G = c
            k_own, ko = jax.random.split(k_own)
            k_oth, kt = jax.random.split(k_oth)
            k_env, ke = jax.random.split(k_env)
            h, logits = policy(h, obs, dn, st)
            act = jnp.where(is_i, jax.random.categorical(ko, logits), jax.random.categorical(kt, logits))
            obs, st, r, r_i, term, dn = env_step(ke, st, act)
            G = G + alive * jnp.stack([g ** t * r, gl ** t * r, g ** t * r_i[i], gl ** t * r_i[i]])
            return (st, obs, h, dn, alive * (1.0 - term), k_own, k_oth, k_env, G), None
        c, _ = jax.lax.scan(body, (st, obs, h1, dn, 1.0 - term, k_own, k_oth, k_env, G0), jnp.arange(1, L))
        return c[-1]

    @jax.jit
    def analyze_state(key, state, obs, done, h):
        h1, logits = policy(h, obs, done, state)
        ka, kf, kb, kv, kall = jax.random.split(key, 5)
        act0 = jax.random.categorical(ka, logits)                                   # one first joint action
        alive = state.state.unit_alive[:N].astype(jnp.float32)
        foc = jax.random.choice(kf, N, (F,), p=alive / jnp.maximum(alive.sum(), 1.0))
        base = jax.random.split(kb, F * M * 3).reshape(F, M, 3, 2)
        fresh = jax.random.split(kv, F * 3 * M * R).reshape(F, 3, M, R, 2)
        keys = jnp.broadcast_to(base[:, None, :, None], (F, 3, M, R, 3, 2))             # condition X: stream X fresh
        keys = jnp.where(jnp.eye(3, dtype=bool)[None, :, None, None, :, None], fresh[:, :, :, :, None], keys)
        keys_all = jax.random.split(kall, F * M * R * 3).reshape(F, 1, M, R, 3, 2)       # all three streams fresh
        keys = jnp.concatenate([keys, keys_all], 1)                                       # (F, 4, M, R, 3, 2)
        foc_b = jnp.broadcast_to(foc[:, None, None, None], (F, 4, M, R)).reshape(-1)
        Gs = jax.vmap(rollout, in_axes=(None, None, None, 0, 0))(state, h1, act0, foc_b, keys.reshape(-1, 3, 2))
        Gs = Gs.reshape(F, 4, M, R, 4)                                                    # last axis: team g, team gl, own g, own gl
        v_src = Gs[:, :3].var(3, ddof=1).mean(2)                                          # (F, 3 sources, 4 returns)
        v_tot = Gs[:, 3].reshape(F, M * R, 4).var(1, ddof=1)                              # (F, 4 returns)
        return jnp.concatenate([v_src, v_tot[:, None]], 1), alive.sum() > 0               # (F, 4, 4)

    @jax.jit
    def collect(key):  # on-policy snapshots, as mirage_smax.py
        k0, key = jax.random.split(key)
        obs, st = jax.vmap(env.reset)(jax.random.split(k0, args.envs))

        def body(c, _):
            obs, st, h, done, key = c
            key, ka, ks = jax.random.split(key, 3)
            h2, logits = jax.vmap(policy)(h, obs, done, st)
            obs2, st2, _, _, _, dn = jax.vmap(env_step)(jax.random.split(ks, args.envs), st, jax.random.categorical(ka, logits))
            return (obs2, st2, h2, dn, key), (obs, st, h, done)
        c0 = (obs, st, jnp.zeros((args.envs, N, H)), jnp.zeros((args.envs, N), bool), key)
        return jax.lax.scan(body, c0, None, max(args.times) + 1)[1]

    t0 = time.time()
    key = jax.random.PRNGKey(args.seed)
    traj = collect(key)
    V, ok = [], []
    for t in args.times:
        for e in range(args.envs):
            snap = jax.tree.map(lambda x: x[t, e], traj)
            key, k = jax.random.split(key)
            v, a = analyze_state(k, snap[1], snap[0], snap[3], snap[2])
            V.append(np.asarray(v))
            ok.append(bool(a))
    V = np.stack(V)[np.array(ok)]                     # (S, F, 4 conditions, 4 returns)
    names = ["team_g", "team_gl", "own_g", "own_gl"]
    rng = np.random.default_rng(0)
    share = lambda V_: V_[:, :, :3].mean((0, 1)) / V_[:, :, 3].mean((0, 1))[None]  # (3 sources, 4 returns)
    boot = np.stack([share(V[rng.integers(0, len(V), len(V))]) for _ in range(1000)])
    m, lo, hi = share(V), *np.percentile(boot, [2.5, 97.5], axis=0)
    out = {"args": vars(args), "n_states": len(V), "sources": ["own later actions", "teammates' later actions", "environment"]}
    for j, nm in enumerate(names):
        out[nm] = {"v_total": float(V[:, :, 3, j].mean()), "share": m[:, j].tolist(), "share_lo": lo[:, j].tolist(), "share_hi": hi[:, j].tolist()}
        print(f"{nm:8s} V {out[nm]['v_total']:.4g}  own {100 * m[0, j]:.1f}% [{100 * lo[0, j]:.1f}, {100 * hi[0, j]:.1f}]  "
              f"teammates {100 * m[1, j]:.1f}% [{100 * lo[1, j]:.1f}, {100 * hi[1, j]:.1f}]  env {100 * m[2, j]:.1f}% "
              f"[{100 * lo[2, j]:.1f}, {100 * hi[2, j]:.1f}]", flush=True)
    json.dump(out, open(args.out, "w"))
    np.savez_compressed(args.out.replace(".json", ".npz"), V=V)
    print(f"{args.map} {args.params}: {len(V)} states  [{time.time() - t0:.0f}s]", flush=True)


if __name__ == "__main__":
    main()
