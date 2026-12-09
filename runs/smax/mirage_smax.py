"""Mirage-style variance decomposition of the per-agent policy-gradient signal on SMAX (Tucker et al. 2018, MARL version).

For a saved team-reward MAPPO actor and on-policy states s, simulator rollouts estimate, for each alive agent i:
  v_own : E_{a^-i} Var_{a_i} Q(s, a_i, a^-i)    signal (depends on agent i's own action)
  v_oth : Var_{a^-i} E_{a_i} Q(s, a_i, a^-i)    teammates' actions; an ideal action-conditioned (LOO) baseline removes it
  v_eps : E Var[G | s, a]                        future randomness; no baseline at time t removes it
for the team return and for the oracle per-agent return (damage split, as ORACLE_REWARD in mappo_fed). Per state and agent:
J teammate draws x K own-action draws x R continuations; finite-sample terms are subtracted in components().
Discounts: GAMMA (Monte Carlo) and GAMMA*GAE_LAMBDA (proxy for the horizon GAE weights).
usage: python mirage_smax.py --map smacv2_20_units --params results/params/q_ckteam20_s0_c3.msgpack --out results/mirage_team20_s0_c3.json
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


def components(G):
    """G[..., J, K, R] -> (v_own, v_oth, v_eps), unbiased for the nested design (teammates j, own action k, continuation r)."""
    J, K, R = G.shape[-3:]
    v_eps = G.var(-1, ddof=1).mean((-1, -2))
    m_jk = G.mean(-1)
    v_own = m_jk.var(-1, ddof=1).mean(-1) - v_eps / R
    v_oth = m_jk.mean(-1).var(-1, ddof=1) - v_own / K - v_eps / (K * R)
    return v_own, v_oth, v_eps


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--map", required=True)
    p.add_argument("--params", required=True)
    p.add_argument("--envs", type=int, default=16, help="parallel episodes that supply snapshot states")
    p.add_argument("--times", type=int, nargs="+", default=[10, 20, 30, 40], help="snapshot steps (states = envs x times)")
    p.add_argument("--J", type=int, default=8)  # v_oth is the small term; more teammate draws resolve it
    p.add_argument("--K", type=int, default=4)
    p.add_argument("--R", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    p.add_argument("--split-bonus", action="store_true", help="rev1127: also decompose the win-bonus part of the team return "
                   "(team_*_win) and the damage part (team_*_dmg) separately")
    p.add_argument("--save-states", default=None, help="rev1127: npz path for the per-state, per-agent components (S, 3, N) "
                   "and alive flags, so that intervals can come from a bootstrap over states")
    args = p.parse_args()

    config = yaml.safe_load(open("mappo_homogenous_rnn_smax.yaml"))
    config.update(MAP_NAME=args.map, FIX_OBS=True)  # every credit run used --fix obs ws and the actnorm wrapper
    raw = fed.HeuristicEnemySMAX(scenario=fed.map_name_to_scenario(args.map), **config["ENV_KWARGS"])
    env = make_wrapper("actnorm")(raw, config["OBS_WITH_AGENT_ID"])
    obs_norm = fed.make_obs_norm(raw, config)
    agents = env.agents
    N, A, nEn, nM = raw.num_allies, raw.action_space(agents[0]).n, raw.num_enemies, raw.num_movement_actions
    L, H = raw.max_steps, config["GRU_HIDDEN_DIM"]
    g, gl = config["GAMMA"], config["GAMMA"] * config["GAE_LAMBDA"]
    J, K, R = args.J, args.K, args.R

    net = fed.ActorRNN(A, config=config)
    obs_dim = raw.observation_space(agents[0]).shape[0]
    template = net.init(jax.random.PRNGKey(0), fed.ScannedRNN.initialize_carry(1, H),
                        (jnp.zeros((1, 1, obs_dim)), jnp.zeros((1, 1)), jnp.zeros((1, 1, A))))
    params = flax.serialization.from_bytes(template, open(args.params, "rb").read())

    def policy(h, obs, done, state):  # one env: h (N, H), done (N,) -> h', logits (N, A)
        o = obs_norm(jnp.stack([obs[a] for a in agents]))
        av = env.get_avail_actions(state)
        h, pi = net.apply(params, h, (o[None], done[None], jnp.stack([av[a] for a in agents])[None]))
        return h, pi.logits[0]

    def env_step(key, state, act):  # one env, act (N,) -> team reward, oracle per-agent reward (N,), terminal, dones
        s0 = state.state
        obs, st, rew, done, _ = env.step(key, state, {a: act[i] for i, a in enumerate(agents)})
        s1, r = st.state, rew[agents[0]]
        dmg = (s0.unit_health - s1.unit_health)[N:] / raw.unit_type_health[s0.unit_types[N:]]
        att = ((act - nM)[:, None] == jnp.arange(nEn)) & s0.unit_alive[:N, None]
        w = att * raw.unit_type_attacks[s0.unit_types[:N]][:, None]
        d = (w / jnp.maximum(w.sum(0, keepdims=True), 1e-8) * dmg[None]).sum(-1) / nEn
        term = done["__all__"]
        r_i = jnp.where(term, r, N * d + (r - d.sum()))  # same as ORACLE_REWARD; terminal state is auto-reset
        return obs, st, r, r_i, term, jnp.stack([done[a] for a in agents])

    def rollout(state, h1, act0, key):  # first joint action fixed, then the policy until the episode ends (masked)
        k0, key = jax.random.split(key)
        obs, st, r, r_i, term, dn = env_step(k0, state, act0)
        G0 = (r, r, r_i, r_i)
        if args.split_bonus:  # win bonus (1.0, SMAX won_battle_bonus) is paid only at a won terminal step; damage reward < 1
            b = (term * (r > 0.999)).astype(r.dtype)
            G0 = G0 + (b, b)
        alive = 1.0 - term

        def body(c, t):
            st, obs, h, dn, alive, key, G = c
            key, ka, ks = jax.random.split(key, 3)
            h, logits = policy(h, obs, dn, st)
            obs, st, r, r_i, term, dn = env_step(ks, st, jax.random.categorical(ka, logits))
            Gp = G
            G = (G[0] + alive * g ** t * r, G[1] + alive * gl ** t * r, G[2] + alive * g ** t * r_i, G[3] + alive * gl ** t * r_i)
            if args.split_bonus:
                b = (term * (r > 0.999)).astype(r.dtype)
                G = G + (Gp[4] + alive * g ** t * b, Gp[5] + alive * gl ** t * b)
            return (st, obs, h, dn, alive * (1.0 - term), key, G), None
        c, _ = jax.lax.scan(body, (st, obs, h1, dn, alive, key, G0), jnp.arange(1, L))
        return c[-1]

    @jax.jit
    def analyze_state(key, state, obs, done, h):
        h1, logits = policy(h, obs, done, state)
        kj, kk, kr = jax.random.split(key, 3)
        aJ = jax.random.categorical(kj, logits, shape=(J, N))                     # teammates' draws
        aK = jax.random.categorical(kk, logits[:, None, None, :], shape=(N, J, K))  # agent i's own draws
        act = jnp.where(jnp.eye(N, dtype=bool)[:, None, None, :], aK[..., None],
                        jnp.broadcast_to(aJ[None, :, None, :], (N, J, K, N)))     # (i, j, k, joint action)
        acts = jnp.repeat(act.reshape(-1, N), R, axis=0)
        Gs = jax.vmap(rollout, in_axes=(None, None, 0, 0))(state, h1, acts, jax.random.split(kr, acts.shape[0]))
        Gt, Gtl, Gi, Gil = Gs[:4]
        own = lambda x: (x.reshape(N, J, K, R, N) * jnp.eye(N)[:, None, None, None, :]).sum(-1)  # agent i's own return
        out = {"team_g": Gt.reshape(N, J, K, R), "team_gl": Gtl.reshape(N, J, K, R), "oracle_g": own(Gi), "oracle_gl": own(Gil)}
        if args.split_bonus:
            Gw, Gwl = Gs[4], Gs[5]
            out.update(team_g_win=Gw.reshape(N, J, K, R), team_gl_win=Gwl.reshape(N, J, K, R),
                       team_g_dmg=(Gt - Gw).reshape(N, J, K, R), team_gl_dmg=(Gtl - Gwl).reshape(N, J, K, R))
        return {k: jnp.stack(components(v)) for k, v in out.items()}, state.state.unit_alive[:N]

    @jax.jit
    def collect(key):  # on-policy snapshots (pre-step state, obs, done, hidden) at every step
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
    res, alive = [], []
    for t in args.times:
        for e in range(args.envs):
            snap = jax.tree.map(lambda x: x[t, e], traj)
            key, k = jax.random.split(key)
            c, a = analyze_state(k, snap[1], snap[0], snap[3], snap[2])
            res.append({k_: np.asarray(v) for k_, v in c.items()})
            alive.append(np.asarray(a))
    alive = np.stack(alive).astype(np.float64)  # (S, N)
    out = {"args": vars(args), "n_states": len(res), "alive_frac": float(alive.mean())}
    rng = np.random.default_rng(0)
    for k in res[0]:
        C = np.stack([r[k] for r in res])  # (S, 3, N): own, oth, eps
        m = lambda C_, a_: (C_ * a_[:, None]).sum((0, 2)) / a_.sum()  # alive-weighted mean over states and agents
        own, oth, eps = m(C, alive)
        boot = []
        for _ in range(1000):
            idx = rng.integers(0, len(res), len(res))
            o_, t_, e_ = m(C[idx], alive[idx])
            boot.append(t_ / (o_ + t_ + e_))
        out[k] = dict(v_own=own, v_oth=oth, v_eps=eps, frac_loo=oth / (own + oth + eps),
                      frac_loo_ci=np.percentile(boot, [2.5, 97.5]).tolist(),
                      snr_state=own / (oth + eps), snr_loo=own / eps)
        print(f"{k:9s} v_own {own:.4g}  v_oth {oth:.4g}  v_eps {eps:.4g}  | ideal LOO removes {100 * oth / (own + oth + eps):.1f}% "
              f"[{100 * out[k]['frac_loo_ci'][0]:.1f}, {100 * out[k]['frac_loo_ci'][1]:.1f}]  SNR state {own / (oth + eps):.4f} "
              f"-> LOO {own / eps:.4f}", flush=True)
    json.dump(out, open(args.out, "w"), default=float)
    if args.save_states:
        np.savez_compressed(args.save_states, alive=alive, **{k: np.stack([r[k] for r in res]) for k in res[0]})
    print(f"{args.map} {args.params}: {len(res)} states, alive {alive.mean():.2f}  [{time.time() - t0:.0f}s]", flush=True)


if __name__ == "__main__":
    main()
