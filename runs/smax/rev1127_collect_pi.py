"""On-policy SMAX batches with policy probabilities and one-step simulator counterfactuals.

Part 1 (batch): E envs x T steps of a saved actor, as collect_traj.py, but storing what the identification analysis
needs: the actor input obs_i (normalised, float16), the policy probabilities pi(. | o_i, h_i), avail, action, team reward,
won flag, alive, and the refined and plain oracle splits (as mappo_fed ORACLE_REFINED / plain; enemy-health units / nEn).
Part 2 (counterfactuals): an independent on-policy rollout of --cf-envs envs; at steps --cf-times, for every agent i,
every action a and --J teammate draws a^-i ~ pi (Assumption 1), one simulator step from the same state gives the team
reward r and agent i's refined oracle share. Then
    c_i(x, a) = E[r - won_bonus | x, a_i = a] - sum_a' pi(a'|o_i) E[r - won_bonus | x, a_i = a']
is the own-action effect of Proposition 1 for the one-step (non-bonus) reward that the LRD reward model fits.
Terminal transitions return the auto-reset state, so the oracle share is invalid there (flag cf_term).
usage: JAX_PLATFORMS=cpu python rev1127_collect_pi.py --map smacv2_20_units --params results/params/q_ckteam20_s0_c3.msgpack \
          --out results/rev_pi_q_ckteam20_s0_c3.npz [--envs 64 --steps 400 --cf-envs 64 --cf-times 10 20 30 40 --J 8]
"""
import argparse
import os
import time

import flax
import jax
import jax.numpy as jnp
import numpy as np
import yaml

import mappo_fed as fed
from smax_masks import make_wrapper

p = argparse.ArgumentParser()
p.add_argument("--map", required=True)
p.add_argument("--params", required=True)
p.add_argument("--envs", type=int, default=64)
p.add_argument("--steps", type=int, default=400)
p.add_argument("--cf-envs", type=int, default=64)
p.add_argument("--cf-times", type=int, nargs="*", default=[10, 20, 30, 40])
p.add_argument("--J", type=int, default=8)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--out", required=True)
args = p.parse_args()

config = yaml.safe_load(open("mappo_homogenous_rnn_smax.yaml"))
config.update(MAP_NAME=args.map, FIX_OBS=True)
raw = fed.HeuristicEnemySMAX(scenario=fed.map_name_to_scenario(args.map), **config["ENV_KWARGS"])
env = make_wrapper("actnorm")(raw, config["OBS_WITH_AGENT_ID"])
obs_norm = fed.make_obs_norm(raw, config)
agents = env.agents
N, A, nEn, nM, H = raw.num_allies, raw.action_space(agents[0]).n, raw.num_enemies, raw.num_movement_actions, config["GRU_HIDDEN_DIM"]
READY = (raw.world_steps_per_env_step - 1) * raw.time_per_step
net = fed.ActorRNN(A, config=config)
template = net.init(jax.random.PRNGKey(0), fed.ScannedRNN.initialize_carry(1, H),
                    (jnp.zeros((1, 1, raw.observation_space(agents[0]).shape[0])), jnp.zeros((1, 1)), jnp.zeros((1, 1, A))))
params = flax.serialization.from_bytes(template, open(args.params, "rb").read())


def splits(s0, s1, act):
    """Refined and plain oracle splits for one env (s0 pre-step, s1 post-step inner states, act (N,))."""
    dmg = (s0.unit_health - s1.unit_health)[N:] / raw.unit_type_health[s0.unit_types[N:]]
    att = ((act - nM)[:, None] == jnp.arange(nEn)) & s0.unit_alive[:N, None]
    w0 = att * raw.unit_type_attacks[s0.unit_types[:N]][:, None]
    dist = jnp.linalg.norm(s0.unit_positions[:N, None] - s0.unit_positions[None, N:], axis=-1)
    ok = (dist < raw.unit_type_attack_ranges[s0.unit_types[:N]][:, None]) & (s0.unit_weapon_cooldowns[:N] <= READY)[:, None]
    w = jnp.where((w0 * ok).sum(0, keepdims=True) > 0, w0 * ok, w0)
    ref = (w / jnp.maximum(w.sum(0, keepdims=True), 1e-8) * dmg[None]).sum(-1) / nEn
    pla = (w0 / jnp.maximum(w0.sum(0, keepdims=True), 1e-8) * dmg[None]).sum(-1) / nEn
    return ref, pla


def policy(h, obs, done, state):  # one env -> h', obs_in (N, D), logits (N, A), avail (N, A)
    o = obs_norm(jnp.stack([obs[a] for a in agents]))
    av = env.get_avail_actions(state)
    av = jnp.stack([av[a] for a in agents])
    h, pi = net.apply(params, h, (o[None], done[None], av[None]))
    return h, o, pi.logits[0], av


def env_step(key, state, act):  # one env -> obs', state', team reward, won, terminal, dones, refined, plain
    obs, st, rew, done, _ = env.step(key, state, {a: act[i] for i, a in enumerate(agents)})
    r = rew[agents[0]]
    term = done["__all__"]
    ref, pla = splits(state.state, st.state, act)
    return obs, st, r, term & (r > 0.999), term, jnp.stack([done[a] for a in agents]), ref, pla


def step(c, _):
    obs, st, h, done, key = c
    key, ka, ks = jax.random.split(key, 3)
    h2, o, logits, av = jax.vmap(policy)(h, obs, done, st)
    act = jax.random.categorical(ka, logits)
    obs2, st2, r, won, term, dn, ref, pla = jax.vmap(env_step)(jax.random.split(ks, act.shape[0]), st, act)
    rec = dict(obs=o.astype(jnp.float16), probs=jax.nn.softmax(logits).astype(jnp.float16), avail=av.astype(jnp.uint8),
               action=act, reward=r, won=won, done=term, alive=st.state.unit_alive[:, :N], oracle_ref=ref, oracle_plain=pla)
    return (obs2, st2, h2, dn, key), (rec, (obs, st, h, done))


def rollout(key, E, T, keep_states):
    k0, key = jax.random.split(key)
    obs, st = jax.vmap(env.reset)(jax.random.split(k0, E))
    c0 = (obs, st, jnp.zeros((E, N, H)), jnp.zeros((E, N), bool), key)
    _, (rec, snaps) = jax.lax.scan(step, c0, None, T)
    return (rec, snaps) if keep_states else (rec, None)


t0 = time.time()
out = {}
if args.envs > 0:
    rec, _ = jax.jit(lambda k: rollout(k, args.envs, args.steps, False))(jax.random.PRNGKey(args.seed))
    out.update({k: np.asarray(v) for k, v in rec.items()})
    print(f"batch {args.steps}x{args.envs}: win episodes {int(out['won'].sum())}, ends {int(out['done'].sum())}, "
          f"mean reward {out['reward'].mean():.4f}  [{time.time() - t0:.0f}s]", flush=True)


@jax.jit
def cf_state(key, state, obs, done, h):
    """All own actions x J teammate draws for every agent, one step each. Returns r (N, A, J), won, term, own refined share."""
    _, o, logits, av = policy(h, obs, done, state)
    kj, ks = jax.random.split(key)
    aJ = jax.random.categorical(kj, logits, shape=(args.J, N))                                # teammates' draws (J, N)
    own = jnp.arange(A)
    act = jnp.where(jnp.eye(N, dtype=bool)[:, None, None, :], own[None, :, None, None],
                    jnp.broadcast_to(aJ[None, None], (N, A, args.J, N)))                       # (i, a, j, joint)
    flat = act.reshape(-1, N)
    _, _, r, won, term, _, ref, _ = jax.vmap(env_step, in_axes=(0, None, 0))(jax.random.split(ks, flat.shape[0]), state, flat)
    sh = lambda x: x.reshape(N, A, args.J, *x.shape[1:])
    refi = (sh(ref) * jnp.eye(N)[:, None, None, :]).sum(-1)                                     # agent i's own share
    return dict(cf_r=sh(r), cf_won=sh(won), cf_term=sh(term), cf_ref=refi, cf_obs=o.astype(jnp.float16),
                cf_probs=jax.nn.softmax(logits).astype(jnp.float16), cf_avail=av.astype(jnp.uint8),
                cf_alive=state.state.unit_alive[:N])


if args.cf_envs > 0 and args.cf_times:
    t1 = time.time()
    _, snaps = jax.jit(lambda k: rollout(k, args.cf_envs, max(args.cf_times) + 1, True))(jax.random.PRNGKey(args.seed + 1000))
    key = jax.random.PRNGKey(args.seed + 2000)
    cf = []
    for t in args.cf_times:
        for e in range(args.cf_envs):
            obs, st, h, done = jax.tree.map(lambda x: x[t, e], snaps)
            key, k = jax.random.split(key)
            cf.append({kk: np.asarray(v) for kk, v in cf_state(k, st, obs, done, h).items()})
    out.update({k: np.stack([c[k] for c in cf]) for k in cf[0]})
    out["cf_t"] = np.repeat(np.array(args.cf_times), args.cf_envs)
    print(f"counterfactual states {len(cf)} (N={N}, A={A}, J={args.J}); terminal share {out['cf_term'].mean():.3f}  "
          f"[{time.time() - t1:.0f}s]", flush=True)
os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
np.savez_compressed(args.out, map=args.map, params=args.params, N=N, A=A, nM=nM, **out)
print(f"saved {args.out} ({os.path.getsize(args.out) / 1e6:.1f} MB) [{time.time() - t0:.0f}s]", flush=True)
