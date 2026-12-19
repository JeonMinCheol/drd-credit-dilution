"""Fixed-checkpoint policy-gradient comparison on SMAX against an independent reference gradient.

For a saved MAPPO actor, per group of m envs: vanilla policy gradients g = sum_{t in S, i} grad log pi(a_ti | h_ti) A_ti / (|S| m N)
on gradient steps S = every --stride-th step, with advantages from
  team_mc : team reward-to-go minus a cross-fitted ridge baseline (plain team credit)
  team_q  : Q(s,a) - V(s), both from K simulator branches of the same actor (team credit with an exact-value baseline, Q^pi)
  cf_q    : Q(s,a) - E_{a_i' ~ pi_i} Q(s, a_i', a_-i) (exact per-agent counterfactual / leave-one-out baseline, COMA's ideal)
  oracle  : damage-split reward-to-go minus ridge baseline
  lrd     : learned additive split (LRD, beta = 1) reward-to-go minus ridge baseline
  team_gae, lrd_gae : GAE with a critic fitted on separate rollouts (the practical value-level credit MAPPO uses)
Reference = (team_q + cf_q) / 2 gradient on separate rollouts (both unbiased for the team gradient), split into two independent
halves whose agreement is reported. Per signal: expected cosine of a batch-n gradient with the reference (bias-corrected),
cosine of the means, per-env trace variance, and the correlation between agents' gradient contributions projected on the
reference direction (forward-mode JVP; independent agents -> ESS ratio 1, fully redundant -> N).
Objective (--disc): gl = gamma*lambda-discounted return (default; ~16-step horizon, the reference is precise at our budget) or
gamma = MAPPO's 0.99 objective (use --tail 100 = SMAX max_steps; its reference is ~4x noisier at 5 units). Every signal,
Q branch, critic target and GAE(disc, lambda) uses the same discount, so all unbiased signals share one expected gradient.
shortcut: Q from K branches with common random numbers; ridge baseline for the MC signals; no PPO clip / adv. normalisation.
usage: python gref_smax.py --map smacv2_10_units --params results/params/q_ckteam10_s0_c2.msgpack --out results/gref_team10_s0_c2.json
"""
import argparse
import json
import time

import flax
import jax
import jax.numpy as jnp
import numpy as np
import optax
import yaml
from jax.flatten_util import ravel_pytree

import mappo_fed as fed
from smax_masks import make_wrapper

NAMES = ("team_mc", "team_q", "cf_q", "oracle", "lrd", "team_gae", "lrd_gae")


def stats(GX, ra, rb, m, n):
    """GX (K, P) group-mean gradients (m envs each); ra, rb independent reference estimates. Unbiased dot products."""
    K = GX.shape[0]
    mu = GX.mean(0)
    S = ((GX - mu) ** 2).sum() / (K - 1)  # trace covariance of a group mean
    mm, rr, num = mu @ mu - S / K, ra @ rb, mu @ (ra + rb) / 2
    ok = mm > 0 and rr > 0  # else the mean is below the noise floor of this many groups
    return dict(align=float(num / np.sqrt((mm + S * m / n) * rr)) if rr > 0 else float("nan"),  # E-cos of a batch-n estimate with the truth
                cos_means=float(num / np.sqrt(mm * rr)) if ok else float("nan"), V=float(S * m),
                rel_noise=float(S * m / n / mm) if mm > 0 else float("nan"))


def score(GX, ra, rb, m, n):
    """stats()["align"] * sqrt(||E ref||^2) for a batch of n envs: ratios between signals do not depend on the noisy reference norm."""
    K, mu = GX.shape[0], GX.mean(0)
    S = ((GX - mu) ** 2).sum() / (K - 1)
    return mu @ (ra + rb) / 2 / np.sqrt(max(mu @ mu - S / K + S * m / n, 1e-300))


def gram(A, B, rows=1024):
    """A @ B.T in float64, in row blocks (A, B may be float32 with ~1e5 columns)."""
    out = np.empty((len(A), len(B)))
    for i in range(0, len(A), rows):
        a = A[i:i + rows].astype(np.float64)
        for j in range(0, len(B), rows):
            out[i:i + rows, j:j + rows] = a @ B[j:j + rows].astype(np.float64).T
    return out


def agent_corr(C):
    """C (K, N) per-agent contributions along the reference. Mean off-diagonal correlation and Var(sum)/sum(Var)."""
    N = C.shape[1]
    cc = np.corrcoef(C.T)
    return dict(agent_corr=float(cc[~np.eye(N, dtype=bool)].mean()), ess_ratio=float(C.sum(1).var() / C.var(0).sum()))


def _selftest():
    rng = np.random.default_rng(0)
    P, K, m, n = 300, 4000, 4, 8
    t = rng.normal(size=P) * 0.3
    ra, rb = t + rng.normal(size=P) * 0.1, t + rng.normal(size=P) * 0.1
    noisy = stats(t + rng.normal(size=(K, P)) * 3.0, ra, rb, m, n)
    quiet = stats(t + rng.normal(size=(K, P)) * 0.5, ra, rb, m, n)
    biased = stats(rng.normal(size=P) * 0.3 + rng.normal(size=(K, P)) * 0.5, ra, rb, m, n)
    assert abs(noisy["cos_means"] - 1) < 0.1 and abs(quiet["cos_means"] - 1) < 0.1, (noisy, quiet)
    assert quiet["align"] > noisy["align"] and abs(biased["cos_means"]) < 0.2, (quiet, noisy, biased)
    z = rng.normal(size=(K, 1))
    assert agent_corr(z + rng.normal(size=(K, 6)) * 1e-3)["ess_ratio"] > 5.9 and agent_corr(rng.normal(size=(K, 6)))["ess_ratio"] < 1.1


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--map", required=True)
    p.add_argument("--params", default="")
    p.add_argument("--m", type=int, default=16, help="envs per group")
    p.add_argument("--groups", type=int, default=16, help="groups per chunk")
    p.add_argument("--chunks", type=int, default=8, help="evaluation chunks")
    p.add_argument("--ref-chunks", type=int, default=8, help="reference chunks (split into two halves)")
    p.add_argument("--stride", type=int, default=4, help="gradient on every stride-th step (branching cost)")
    p.add_argument("--K", type=int, default=8, help="simulator branches per state and first action")
    p.add_argument("--tail", type=int, default=64, help="return horizon (rollout tail and branch length; 100 = SMAX max_steps)")
    p.add_argument("--disc", choices=["gl", "gamma", "both"], default="gl", help="objective discount (see docstring); both = gamma and gl "
                   "from the same rollouts and branch trajectories (signals and Gram files get an @gamma / @gl suffix)")
    p.add_argument("--boot", type=int, default=100, help="group-level bootstrap replicates for the printed CIs (0: skip; use gram_analysis.py)")
    p.add_argument("--ref-budget", type=float, default=0, help="if > 0: run reference chunks until this many seconds have passed (at least 2, at most --ref-chunks)")
    p.add_argument("--fast-gae", action="store_true", help="cheap run for team_gae vs lrd_gae: reference from team_q only (2 first actions per state), no branches in the eval phase")
    p.add_argument("--block-envs", type=int, default=16384, help="parallel branch envs per block (memory)")
    p.add_argument("--rm-chunks", type=int, default=2)
    p.add_argument("--rm-steps", type=int, default=4000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--state", default="", help="full train state from dyn_smax.py --ckpt-full (actor params + optimizer state; replaces --params)")
    p.add_argument("--save-ref", default="", help="save the reference as chunk-mean gradients per discount (.npz)")
    p.add_argument("--load-ref", default="", help="load a --save-ref file instead of computing the reference (use with --chunks 0)")
    p.add_argument("--dtheta", type=int, default=0, help="with --state: this many 256-env rollouts -> 2x batches of 128 envs; per batch the full "
                   "MAPPO actor update (4 epochs x 4 minibatches, clip, adv. norm., grad clip, the checkpoint's Adam state) from team_gae and "
                   "lrd_gae advantages (gamma = 0.99, lambda = 0.95, bootstrap at T); reports the update's component along each reference")
    p.add_argument("--dtheta-eval", type=int, default=0, help="with --dtheta: evaluate theta0 and each updated actor on this many episodes "
                   "from reset with common random numbers (same initial states and sampling keys), first-episode team return")
    p.add_argument("--agent-var", action="store_true", help="eval phase: per-agent gradients for team_gae / lrd_gae -> sum of per-agent trace "
                   "variances vs sum of inter-agent trace covariances (full parameter space) and the mean gradient's squared norm")
    p.add_argument("--gram-out", default="", help="if set: save per-group Gram matrices (.npz) of reference and eval gradients, enough to recompute every statistic offline (reference subsampling, chunk-level bootstrap)")
    p.add_argument("--rep", action="store_true", help="DRD GAE with the reward of paper Eq. (2) at beta = 1, N d_i "
                   "(no mean preservation), instead of r + N d_i - sum_j d_j")
    p.add_argument("--out", required=True)
    args = p.parse_args()

    config = yaml.safe_load(open("mappo_homogenous_rnn_smax.yaml"))
    config.update(MAP_NAME=args.map, FIX_OBS=True)
    raw = fed.HeuristicEnemySMAX(scenario=fed.map_name_to_scenario(args.map), **config["ENV_KWARGS"])
    env = make_wrapper("actnorm")(raw, config["OBS_WITH_AGENT_ID"])
    obs_norm = fed.make_obs_norm(raw, config)
    agents = env.agents
    N, A, nEn, nM = raw.num_allies, raw.action_space(agents[0]).n, raw.num_enemies, raw.num_movement_actions
    L, H, T, n = raw.max_steps, config["GRU_HIDDEN_DIM"], config["NUM_STEPS"], config["NUM_ENVS"]
    gamma = config["GAMMA"]
    lam = config["GAE_LAMBDA"]
    gl = gamma * lam
    DISCS = [("gamma", gamma), ("gl", gl)] if args.disc == "both" else [(args.disc, gl if args.disc == "gl" else gamma)]
    nD, NS = len(DISCS), len(NAMES)
    DV = jnp.array([d for _, d in DISCS], jnp.float32)
    ALL = [nm if nD == 1 else f"{nm}@{tag}" for tag, _ in DISCS for nm in NAMES]  # signal index = discount * NS + name
    M, G, m, st_ = args.m * args.groups, args.groups, args.m, args.stride
    Tp = T // st_
    W = float(getattr(raw, "map_width", 32))
    nfa = 2 if args.fast_gae else 2 + N  # first actions branched per state
    blk = 2 ** int(np.log2(max(args.block_envs // (args.K * nfa), 1)))
    assert (Tp * M) % blk == 0, (Tp * M, blk)

    net = fed.ActorRNN(A, config=config)
    obs_dim = raw.observation_space(agents[0]).shape[0]
    template = net.init(jax.random.PRNGKey(0), fed.ScannedRNN.initialize_carry(1, H),
                        (jnp.zeros((1, 1, obs_dim)), jnp.zeros((1, 1)), jnp.zeros((1, 1, A))))
    if args.state:  # full train state: actor params here, optimizer state for --dtheta
        raw_state = flax.serialization.msgpack_restore(open(args.state, "rb").read())
        params = flax.serialization.from_state_dict(template, raw_state["actor"]["params"])
    else:
        params = flax.serialization.from_bytes(template, open(args.params, "rb").read())
    flat0, unravel = ravel_pytree(params)

    def feats(s):  # ridge-baseline features per agent: global + own unit + time
        hp = s.unit_health / raw.unit_type_health[s.unit_types]
        glob = jnp.concatenate([hp, s.unit_alive.astype(jnp.float32), (s.unit_positions / W).ravel(), jnp.array([s.time / L, 1.0])])
        own = jnp.concatenate([hp[:N, None], s.unit_positions[:N] / W, jax.nn.one_hot(s.unit_types[:N], 8)], 1)
        return jnp.concatenate([jnp.broadcast_to(glob, (N, glob.shape[0])), own], 1)

    def env_step(key, state, act):  # single env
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

    def act_step(h, ob, done, st):  # single env: normalised obs, avail mask, next hidden, logits (N, A)
        o = obs_norm(jnp.stack([ob[a] for a in agents]))
        av = (lambda d: jnp.stack([d[a] for a in agents]))(env.get_avail_actions(st))
        h2, pi = net.apply(params, h, (o[None], done[None], av[None]))
        return o, av, h2, pi.logits[0]

    def rollout(key, rp=None):
        """Time-major on-policy data. Gradient steps (first T): o, done, av, env states, hidden, logits (for branching).
        Over all T + tail steps: act, r, r_i, term, f and the learned split dh (if rp is given, computed per step).
        Two scans with one key stream = the original single scan; the tail does not stack observations (20 units: obs dim
        ~1.2k, the full stack was 5.4 GB and ran out of memory on an 11 GB card)."""
        k0, key = jax.random.split(key)
        obs, st = jax.vmap(env.reset)(jax.random.split(k0, M))

        def body(full):
            def b(c, _):
                obs, st, h, done, key = c
                key, ka, ks = jax.random.split(key, 3)
                o, av, h2, lg = jax.vmap(act_step)(h, obs, done, st)
                act = jax.random.categorical(ka, lg)
                f = jax.vmap(lambda s: feats(s.state))(st)
                obs2, st2, r, r_i, term, dn = jax.vmap(env_step)(jax.random.split(ks, M), st, act)
                dh = rnet.apply(rp, x_of(o, act)) if rp is not None else jnp.zeros(act.shape)
                light = (act, r, r_i, term, f, dh)
                return (obs2, st2, h2, dn, key), ((o, done, av, st, h2, lg) + light if full else light)
            return b
        c0 = (obs, st, jnp.zeros((M, N, H)), jnp.zeros((M, N), bool), key)
        c1, head = jax.lax.scan(body(True), c0, None, T)
        tail = jax.lax.scan(body(False), c1, None, args.tail)[1]
        return head[:6] + tuple(jnp.concatenate([a, b_]) for a, b_ in zip(head[6:], tail))

    def cont(key, st, h, act):  # discounted returns (one per discount) of one continuation: first joint action `act`, then the actor
        key, k0 = jax.random.split(key)
        obs, st, r0, _, term0, dn = env_step(k0, st, act)

        def b(c, _):
            obs, st, h, dn, alive, disc, key = c
            key, ka, ks = jax.random.split(key, 3)
            _, _, h, lg = act_step(h, obs, dn, st)
            obs, st, r, _, term, dn = env_step(ks, st, jax.random.categorical(ka, lg))
            return (obs, st, h, dn, alive * (1.0 - term), disc * DV, key), disc * alive * r
        rs = jax.lax.scan(b, (obs, st, h, dn, 1.0 - term0, DV, key), None, args.tail - 1)[1]
        return r0 + rs.sum(0)

    def branch_state(key, st, h, act, lg):  # team_q (D,) and cf_q (N, D) for one state
        def one(k):
            smp = jax.random.categorical(jax.random.fold_in(k, 1), lg)
            fa = jnp.concatenate([act[None], smp[None]] + ([] if args.fast_gae else [jnp.where(jnp.eye(N, dtype=bool), smp[None], act[None])]))
            return jax.vmap(lambda a: cont(k, st, h, a))(fa)  # same continuation key for every first action (CRN)
        R = jax.vmap(one)(jax.random.split(key, args.K)).mean(0)  # (first actions, D)
        return R[0] - R[1], (jnp.zeros((N, nD)) if args.fast_gae else R[0] - R[2:])

    def branches(key, st, h, act, lg):  # over S states (leading dim) in blocks
        S = act.shape[0]
        resh = lambda x: x.reshape((S // blk, blk) + x.shape[1:])
        z = jax.tree_util.tree_map(resh, (jax.random.split(key, S), st, h, act, lg))
        out = jax.lax.map(lambda y: jax.vmap(branch_state)(*y), z)
        return jax.tree_util.tree_map(lambda x: x.reshape((S,) + x.shape[2:]), out)

    def rtg(r, term, disc):
        tm = term.reshape(term.shape + (1,) * (r.ndim - 2))
        return jax.lax.scan(lambda G_, x: ((x[0] + disc * (1 - x[1]) * G_),) * 2, jnp.zeros_like(r[0]), (r, tm), reverse=True)[1]

    def crossfit(X, y, part):  # ridge fitted on the other half of the groups (baseline independent of a_i)
        Xf, yf = X.reshape(-1, X.shape[-1]), y.reshape(-1)
        pf = jnp.broadcast_to(part, y.shape).reshape(-1)
        out = jnp.zeros_like(yf)
        for hh in (0, 1):
            wgt = (pf != hh).astype(jnp.float32)
            XtX = (Xf * wgt[:, None]).T @ Xf
            w = jnp.linalg.solve(XtX + 1e-3 * jnp.trace(XtX) / XtX.shape[0] * jnp.eye(XtX.shape[0]), (Xf * wgt[:, None]).T @ yf)
            out = jnp.where(pf == hh, Xf @ w, out)
        return out.reshape(y.shape)

    rnet = fed.RewardNet()
    x_of = lambda o, act: jnp.concatenate([o, jax.nn.one_hot(act, A)], -1)

    def fit_rm(key):  # learned additive decomposer (as in LRD), fitted on separate rollouts
        @jax.jit
        def rm_data(k):  # inside jit so the unused rollout outputs (env states, hidden) are never materialised
            o, _, _, _, _, _, act, r, _, term = rollout(k)[:10]
            return x_of(o, act[:T]).reshape(T * M, N, -1), r[:T].reshape(-1), 1.0 - term[:T].reshape(-1)
        data = []
        for _ in range(args.rm_chunks):
            key, k = jax.random.split(key)
            data.append(jax.device_get(rm_data(k)))  # joined on the host: at 30 units the chunks and their join do not fit in 11 GB
        X, R, NT = (jnp.asarray(np.concatenate(z)) for z in zip(*data))
        opt = optax.adam(1e-3)
        rp = rnet.init(jax.random.PRNGKey(1), X[:1])

        def train(rp, X, R, NT, keys):
            def step(c, k):
                p_, s_ = c
                i = jax.random.randint(k, (8192,), 0, X.shape[0])
                lf = lambda q: (jnp.square(rnet.apply(q, X[i]).sum(-1) - R[i]) * NT[i]).sum() / jnp.maximum(NT[i].sum(), 1.0)
                u, s_ = opt.update(jax.grad(lf)(p_), s_)
                return (optax.apply_updates(p_, u), s_), None
            return jax.lax.scan(step, (rp, opt.init(rp)), keys)[0][0]
        return jax.jit(train)(rp, X, R, NT, jax.random.split(key, args.rm_steps))

    def lrd_reward(dh, r, term):  # per-agent LRD reward, beta = 1, from the per-step split dh = rnet(rp, x_of(o, act))
        if args.rep:  # Eq. (2) at beta = 1: N d_i; episode ends keep the team reward, as in training
            return jnp.where(term[..., None], r[..., None], N * dh)
        return jnp.where(term[..., None], r[..., None], r[..., None] + N * dh - dh.sum(-1, keepdims=True))

    def fit_v(key, rp):  # critics for GAE on separate rollouts: V for the team return and per-agent V for the LRD return, per discount
        @jax.jit
        def v_data(k):
            r, _, term, f, dh = rollout(k, rp)[7:]
            yt = jnp.stack([jnp.broadcast_to(rtg(r, term, ds)[..., None], f.shape[:-1]) for _, ds in DISCS], -1)
            yl = jnp.stack([rtg(lrd_reward(dh, r, term), term, ds) for _, ds in DISCS], -1)
            return f[:T].reshape(T * M, N, -1), yt[:T].reshape(T * M, N, nD), yl[:T].reshape(T * M, N, nD)
        F, YT, YL = (jnp.asarray(np.concatenate(z)) for z in zip(*[jax.device_get(v_data(k)) for k in jax.random.split(key, args.rm_chunks)]))
        opt = optax.adam(1e-3)

        def train(F, Y, k):
            vp = rnet.init(jax.random.PRNGKey(2), F[:1])

            def step(c, kk):
                p_, s_ = c
                i = jax.random.randint(kk, (8192,), 0, F.shape[0])
                u, s_ = opt.update(jax.grad(lambda q: jnp.square(rnet.apply(q, F[i]) - Y[i]).mean())(p_), s_)
                return (optax.apply_updates(p_, u), s_), None
            return jax.lax.scan(step, (vp, opt.init(vp)), jax.random.split(k, args.rm_steps))[0][0]
        tr = jax.jit(train)
        ev = lambda vp, Y: float(1 - jnp.square(rnet.apply(vp, F) - Y).mean() / Y.var())
        vps = []
        for di, (tag, _) in enumerate(DISCS):  # single discount: fold_in(key, 1) / (key, 2) as before
            vps.append((tr(F, YT[..., di], jax.random.fold_in(key, 1 + 2 * di)), tr(F, YL[..., di], jax.random.fold_in(key, 2 + 2 * di))))
            print(f"critic fit R2 (train data){'' if nD == 1 else ' ' + tag}: team {ev(vps[-1][0], YT[..., di]):.3f}  "
                  f"lrd {ev(vps[-1][1], YL[..., di]):.3f}", flush=True)
        return vps

    def make_chunk(do_branch, sel, proj):
      """sel: signal indices (into ALL) whose gradients are computed (the others are dead code for XLA);
      proj: also project each agent's contribution on its discount's reference direction (eval phase)."""
      @jax.jit
      def chunk(key, rp, vps, ref_trees):  # per group: flat gradient (and per-agent reference projections) for the selected signals
        k1, k2 = jax.random.split(key)
        o, done, av, st, h2, lg, act, r, r_i, term, f, dh = rollout(k1, rp)
        flat = lambda x: x[:T:st_].reshape((Tp * M,) + x.shape[2:])
        if do_branch:
            tq, cq = branches(k2, jax.tree_util.tree_map(flat, st), flat(h2), flat(act), flat(lg))
        else:  # signals that need simulator branches are left at zero (not selected)
            tq, cq = jnp.zeros((Tp * M, nD)), jnp.zeros((Tp * M, N, nD))
        put = lambda z: jnp.zeros((T, M, N)).at[::st_].set(z.reshape(Tp, M, -1) * jnp.ones((1, 1, N)))
        r_l = lrd_reward(dh, r, term)
        part = ((jnp.arange(M) // m) % 2)[None, :, None]
        mask = (jnp.arange(T) % st_ == 0).astype(jnp.float32)[:, None, None]
        ridge = lambda G_: (G_ - crossfit(f[:T], G_, part)) * mask
        adv = ()
        for di, (_, ds) in enumerate(DISCS):
            def gae(rr, v):  # delta_t = r_t + disc (1 - term_t) V(s_t+1) - V(s_t), summed with disc * lambda
                dl = rr + ds * (1.0 - term[..., None]) * jnp.concatenate([v[1:], v[-1:]], 0) - v
                return rtg(dl, term, ds * lam)[:T]
            adv += (ridge(jnp.broadcast_to(rtg(r, term, ds)[..., None], r_i.shape)[:T]), put(tq[:, di]), put(cq[..., di]),
                    ridge(rtg(r_i, term, ds)[:T]), ridge(rtg(r_l, term, ds)[:T]),
                    gae(jnp.broadcast_to(r[..., None], r_l.shape), rnet.apply(vps[di][0], f)) * mask,
                    gae(r_l, rnet.apply(vps[di][1], f)) * mask)
        adv = tuple(adv[i] for i in sel)
        grp = lambda x: x[:T].reshape((T, G, m) + x.shape[2:]).swapaxes(0, 1)

        def g_one(o_, d_, a_, act_, *As):
            def lp(pr):
                _, pi = net.apply(pr, jnp.zeros((m * N, H)), (o_.reshape(T, m * N, -1), d_.reshape(T, m * N), a_.reshape(T, m * N, -1)))
                return pi.log_prob(act_.reshape(T, m * N)).reshape(T, m, N)
            scale = 1.0 / (m * Tp * N)
            _, pull = jax.vjp(lp, params)
            gs = tuple(ravel_pytree(pull(A_ * scale)[0])[0] for A_ in As)
            if not proj:
                return gs, (), ()
            dlp = [jax.jvp(lp, (params,), (rt,))[1] for rt in ref_trees]
            pa = tuple(jax.lax.map(lambda msk: ravel_pytree(pull(A_ * scale * msk)[0])[0], jnp.eye(N)[:, None, None, :])
                       for i, A_ in zip(sel, As) if i in av_sel)  # (N, P) per agent-variance signal: agent i's share of gs
            return gs, tuple((dlp[i // NS] * A_).sum((0, 1)) * scale for i, A_ in zip(sel, As)), pa
        gs, cs, pa = jax.lax.map(lambda x: g_one(*x), (grp(o), grp(done), grp(av), grp(act)) + tuple(grp(A_) for A_ in adv))
        pa = tuple((x.sum(0), jnp.square(x).sum(-1)) for x in pa)  # per signal: sum over groups (N, P), squared norms (G, N)
        return (gs, cs, pa), term[:T].mean()
      return chunk
    ref_sel = tuple(di * NS + j for di in range(nD) for j in ((1,) if args.fast_gae else (1, 2)))  # team_q (+ cf_q)
    eval_sel = tuple(i for i in range(nD * NS) if not (args.fast_gae and i % NS in (1, 2)))
    av_sel = tuple(di * NS + j for di in range(nD) for j in (NAMES.index("team_gae"), NAMES.index("lrd_gae"))) if args.agent_var else ()
    chunk_ref, chunk_eval = make_chunk(True, ref_sel, False), make_chunk(not args.fast_gae, eval_sel, True)

    t0 = time.time()
    key = jax.random.PRNGKey(args.seed)
    key, k = jax.random.split(key)
    rp = fit_rm(k)
    print(f"reward model fitted [{time.time() - t0:.0f}s]  branch block {blk} states", flush=True)
    key, k = jax.random.split(key)
    vps = fit_v(k, rp)

    def run(chunks, ref_trees, tag, chunk, sel):
        nonlocal key
        GS, CS = [[] for _ in ALL], [[] for _ in ALL]
        for c in range(chunks):
            if tag == "reference" and args.ref_budget and c >= 2 and time.time() - t0 > args.ref_budget:
                print(f"reference budget reached after {c} chunks", flush=True)
                break
            key, k = jax.random.split(key)
            (gs, cs, pa), ep = chunk(k, rp, vps, ref_trees)
            for (i, (ps, pq)) in zip([j for j in sel if j in av_sel], pa):
                AV.setdefault(i, [0.0, [], []])
                AV[i][0] = AV[i][0] + np.asarray(ps, np.float64)
                AV[i][1].append(np.asarray(pq, np.float64))
                if args.gram_out:  # per-chunk per-agent sums: chunk-level agent Grams give bootstrap CIs for the decomposition
                    AV[i][2].append(np.asarray(ps, np.float32))
            for o_, i in enumerate(sel):
                GS[i].append(np.asarray(gs[o_], np.float32))  # float32 on the device anyway; statistics in float64
                if cs:
                    CS[i].append(np.asarray(cs[o_], np.float64))
            if c % 20 == 0 or c == chunks - 1:
                print(f"{tag} chunk {c}/{chunks} episode-end rate {float(ep):.4f} [{time.time() - t0:.0f}s]", flush=True)
        return [np.concatenate(x) if x else None for x in GS], [np.concatenate(x) if x else None for x in CS]

    refs = []  # per discount: reference group gradients, the two half means, their mean, unit direction, chunk means
    unit = lambda v: unravel(jnp.asarray(v / np.linalg.norm(v), jnp.float32))
    if args.load_ref:
        assert args.chunks == 0, "a loaded reference has no group gradients: use --chunks 0"
        lr_ = np.load(args.load_ref)
        for dtag, _ in DISCS:
            Rc = lr_[f"ref_chunks_{dtag}"]
            h_ = len(Rc) // 2
            ra, rb = Rc[:h_].mean(0, dtype=np.float64), Rc[h_:].mean(0, dtype=np.float64)
            refs.append((None, ra, rb, (ra + rb) / 2, unit((ra + rb) / 2), Rc))
        print(f"reference loaded from {args.load_ref} ({len(Rc)} chunks)", flush=True)
    else:
        zero = [jax.tree_util.tree_map(jnp.zeros_like, params)] * nD
        GR, _ = run(args.ref_chunks, zero, "reference", chunk_ref, ref_sel)
        for di in range(nD):
            rg = GR[di * NS + 1] if args.fast_gae else (GR[di * NS + 1] + GR[di * NS + 2]) / 2
            h_ = len(rg) // 2
            ra, rb = rg[:h_].mean(0, dtype=np.float64), rg[h_:].mean(0, dtype=np.float64)
            rbar = (ra + rb) / 2
            refs.append((rg, ra, rb, rbar, unit(rbar), rg.reshape(-1, G, rg.shape[-1]).mean(1)))
        del GR
        if args.save_ref:
            np.savez(args.save_ref, groups_per_chunk=G, **{f"ref_chunks_{dtag}": r_[5] for (dtag, _), r_ in zip(DISCS, refs)})
            print(f"saved reference chunk means to {args.save_ref}", flush=True)
    AV = {}  # agent-variance accumulators per signal index: [sum of per-agent group gradients (N, P), squared norms per chunk (G, N)]
    GE, CE = run(args.chunks, [r_[4] for r_ in refs], "eval", chunk_eval, eval_sel)
    out = dict(args=vars(args), n_batch=n, groups=args.chunks * G, P=int(flat0.size))
    rng = np.random.default_rng(0)
    nb = n // m
    for di, (dtag, _) in enumerate(DISCS):
        ref_g, ra, rb, rbar = refs[di][:4]
        h_ = len(ref_g) // 2 if ref_g is not None else 0
        sfx = "" if nD == 1 else f"@{dtag}"
        GEd, CEd = GE[di * NS:(di + 1) * NS], CE[di * NS:(di + 1) * NS]
        if args.gram_out and ref_g is not None:  # all statistics are bilinear in the group gradients: Grams + cross products replace the (K, P) arrays
            path = args.gram_out if nD == 1 else args.gram_out.replace(".npz", f"_{dtag}.npz")
            sig = [(nm, GX, CX) for nm, GX, CX in zip(NAMES, GEd, CEd) if GX is not None]
            np.savez(path, groups_per_chunk=G, m=m, n_batch=n, ref_gram=gram(ref_g, ref_g),
                     **{f"gram_{nm}": gram(GX, GX) for nm, GX, _ in sig}, **{f"cross_{nm}": gram(GX, ref_g) for nm, GX, _ in sig},
                     **{f"contrib_{nm}": CX for nm, _, CX in sig},

                     **({"xgram_team_gae_lrd_gae": gram(GEd[NAMES.index("team_gae")], GEd[NAMES.index("lrd_gae")])}
                        if GEd[NAMES.index("team_gae")] is not None and GEd[NAMES.index("lrd_gae")] is not None else {}))
            print(f"saved Grams to {path} [{time.time() - t0:.0f}s]", flush=True)
        out["ref_agreement" + sfx] = float(ra @ rb / np.linalg.norm(ra) / np.linalg.norm(rb))
        out["ref_snr" + sfx] = float("nan") if ref_g is None else float(ra @ rb / max(((ref_g[:h_] - ra) ** 2).sum() / (h_ - 1) / h_, 1e-300))
        has_cf, tg = GEd[2] is not None, NAMES.index("team_gae")
        GEd = [None if GX is None else GX.astype(np.float64) for GX in GEd]
        for name, GX, CX in zip(NAMES, GEd, CEd):
            if GX is None:  # signal not computed in this mode
                continue
            s = stats(GX, ra, rb, m, n) | agent_corr(CX)
            # projected per-agent contributions: mean signal and spread across groups, reported separately (not just their correlation)
            s["proj_mean"], s["proj_var"] = float(CX.mean()), float(CX.var(0, ddof=1).mean())
            s["align_minus_team_gae"] = float(s["align"] - stats(GEd[tg], ra, rb, m, n)["align"])  # paired: same rollouts and reference
            if has_cf:
                s["rel_to_cf_q"] = float(score(GX, ra, rb, m, n) / score(GEd[2], ra, rb, m, n))  # align / align(cf_q): free of the reference norm
            if args.boot:
                bs = []
                for _ in range(args.boot):
                    i, j = rng.integers(0, len(GX), len(GX)), rng.integers(0, h_, h_)
                    ra_, rb_ = ref_g[:h_][j].mean(0), ref_g[h_:][j].mean(0)
                    bs.append((stats(GX[i], ra_, rb_, m, n)["align"], stats(GEd[0][i], ra_, rb_, m, n)["align"],
                               score(GX[i], ra_, rb_, m, n) / score(GEd[2][i], ra_, rb_, m, n) if has_cf else np.nan,
                               stats(GEd[tg][i], ra_, rb_, m, n)["align"]))
                bs = np.array(bs)
                s["align_ci"] = np.nanpercentile(bs[:, 0], [2.5, 97.5]).tolist()
                s["align_minus_team_mc_ci"] = np.nanpercentile(bs[:, 0] - bs[:, 1], [2.5, 97.5]).tolist()
                s["align_minus_team_gae_ci"] = np.nanpercentile(bs[:, 0] - bs[:, 3], [2.5, 97.5]).tolist()
                if has_cf:
                    s["rel_to_cf_q_ci"] = np.nanpercentile(bs[:, 2], [2.5, 97.5]).tolist()
            Bt = len(GX) // nb  # raw cosine of disjoint batch-n estimates with the (noisy) reference mean
            s["raw_cos"] = float(np.mean([GX[b * nb:(b + 1) * nb].mean(0) @ rbar / np.linalg.norm(GX[b * nb:(b + 1) * nb].mean(0)) / np.linalg.norm(rbar) for b in range(Bt)]))
            ii = di * NS + NAMES.index(name)
            if ii in AV:  # tr Var(sum_i g_i) = sum_i tr Var(g_i) + sum_{i != j} tr Cov(g_i, g_j); group gradient = sum_i g_i
                Ks = len(GX)
                mu_i = AV[ii][0] / Ks  # (N, P)
                var_i = (np.concatenate(AV[ii][1]).sum(0) - Ks * (mu_i ** 2).sum(-1)) / (Ks - 1)  # (N,) per-agent trace variance
                S_tot = s["V"] / m  # trace covariance of one group gradient (stats: V = S * m)
                mu = GX.mean(0)
                s["agent_var"] = dict(sum_var=float(var_i.sum()), sum_cov=float(S_tot - var_i.sum()), cov_over_var=float((S_tot - var_i.sum()) / var_i.sum()),
                                      mean_sq=float(mu @ mu - S_tot / Ks), per_agent_mean_sq=float(((mu_i ** 2).sum(-1) - var_i / Ks).mean()),
                                      var_i_minmax=[float(var_i.min()), float(var_i.max())])
                if args.gram_out and AV[ii][2]:
                    # agent_gram[(c, i), (c', j)] = <sum over chunk c's groups of agent i's gradient, same for (c', j)>;
                    # sq[c, k, i] = ||agent i's gradient in group k of chunk c||^2. With these, ||sum_i E g_i||^2, sum_i ||E g_i||^2,
                    # sum_i tr Var(g_i) and the cross-agent covariance are bootstrapped over chunks (paper_numbers.py).
                    Sc = np.stack(AV[ii][2])  # (C, N, P)
                    apath = args.gram_out.replace(".npz", f"_agents_{name}{'' if nD == 1 else '_' + dtag}.npz")
                    np.savez(apath, agent_gram=gram(Sc.reshape(-1, Sc.shape[-1]), Sc.reshape(-1, Sc.shape[-1])),
                             sq=np.stack(AV[ii][1]), groups_per_chunk=G, n_agents=Sc.shape[1], m=m, n_batch=n)
                    print(f"saved agent Gram to {apath}", flush=True)
            out[name + sfx] = s
            ci = lambda k_: f" [{s[k_][0]:+.3f}, {s[k_][1]:+.3f}]" if k_ in s else ""
            print(f"{args.map} [{name + sfx:12s}] align {s['align']:.3f}{ci('align_ci')} "
                  + (f"rel cf_q {s['rel_to_cf_q']:.2f}{ci('rel_to_cf_q_ci')} " if has_cf else "")
                  + f"minus team_gae {s['align_minus_team_gae']:+.3f}{ci('align_minus_team_gae_ci')} "
                  f"proj mean {s['proj_mean']:.3g} var {s['proj_var']:.3g} "
                  f"cos(means) {s['cos_means']:.3f} V {s['V']:.3g} noise/signal {s['rel_noise']:.3g} raw cos {s['raw_cos']:.3f} "
                  f"agent corr {s['agent_corr']:.3f} ESS ratio {s['ess_ratio']:.2f}", flush=True)
        print(f"reference agreement{sfx} cos(ra, rb) {out['ref_agreement' + sfx]:.3f}  [{time.time() - t0:.0f}s]", flush=True)
    if args.dtheta:
        out["dtheta"] = dtheta_phase(args, locals())
    json.dump(out, open(args.out, "w"), default=float)


def dtheta_phase(args, L):
    """Gradient check (b): the full MAPPO actor update from the checkpoint's optimizer state, team vs LRD advantages, on the
    same batches and minibatch permutations. Its component along each discount's reference r = (ra + rb) / 2 is the
    first-order change of that objective; cos uses the bias-corrected reference norm sqrt(ra . rb)."""
    assert args.state, "--dtheta needs --state (optimizer state)"
    params, net, rollout, lrd_reward, rtg, rnet = L["params"], L["net"], L["rollout"], L["lrd_reward"], L["rtg"], L["rnet"]
    rp, vps, refs, DISCS, flat0, key = L["rp"], L["vps"], L["refs"], L["DISCS"], L["flat0"], L["key"]
    T, M, N, H, n, gamma, lam, t0 = L["T"], L["M"], L["N"], L["H"], L["n"], L["gamma"], L["lam"], L["t0"]
    env, obs_norm, agents, env_step, unravel, raw_env = L["env"], L["obs_norm"], L["agents"], L["env_step"], L["unravel"], L["raw"]
    assert M == 2 * n, "--m * --groups must be twice NUM_ENVS (two training batches per rollout)"
    gi = [t for t, _ in DISCS].index("gamma")  # MAPPO's GAE uses gamma = 0.99 critics
    meta = json.load(open(args.state.replace(".msgpack", ".json")))
    nMB, nEp, clip = meta["NUM_MINIBATCHES"], meta["UPDATE_EPOCHS"], meta["CLIP_EPS"]
    sched = lambda count: meta["LR"] * (1.0 - (count // (nMB * nEp)) / meta["NUM_UPDATES"])
    tx = optax.chain(optax.clip_by_global_norm(meta["MAX_GRAD_NORM"]),
                     optax.adam(learning_rate=sched if meta["ANNEAL_LR"] else meta["LR"], eps=1e-5))
    raw = flax.serialization.msgpack_restore(open(args.state, "rb").read())
    opt0 = flax.serialization.from_state_dict(tx.init(params), raw["actor"]["opt_state"])

    def zero_mu(st):  # same preconditioner (nu) and step count, no momentum from earlier batches: this batch's own update
        if isinstance(st, optax.ScaleByAdamState):
            return st._replace(mu=jax.tree_util.tree_map(jnp.zeros_like, st.mu))
        if isinstance(st, tuple) and not hasattr(st, "_fields"):
            return tuple(zero_mu(z) for z in st)
        return st
    opt0z = zero_mu(opt0)
    assert any(isinstance(z, optax.ScaleByAdamState) for z in jax.tree_util.tree_leaves(opt0z, is_leaf=lambda z: isinstance(z, optax.ScaleByAdamState)))
    NA = N * n
    cols = lambda x: x.swapaxes(1, 2).reshape((x.shape[0], NA) + x.shape[3:])  # (T, E, N, ...) -> agent-major (T, N*E, ...)

    def ppo_delta(k, o_, d_, a_, act_, adv_, s0):  # exactly mappo_fed's actor update (FIX_DEAD / ACTOR_ENV_FRAC off)
        _, pi0 = net.apply(params, jnp.zeros((NA, H)), (o_, d_, a_))
        lp_old = pi0.log_prob(act_)

        def mb(c, idx):
            p_, s_ = c

            def loss(pp):
                _, pi = net.apply(pp, jnp.zeros((idx.shape[0], H)), (o_[:, idx], d_[:, idx], a_[:, idx]))
                ratio = jnp.exp(pi.log_prob(act_[:, idx]) - lp_old[:, idx])
                g = adv_[:, idx]
                g = (g - g.mean()) / (g.std() + 1e-8)
                la = -jnp.minimum(ratio * g, jnp.clip(ratio, 1.0 - clip, 1.0 + clip) * g).mean()
                return la - meta["ENT_COEF"] * pi.entropy().mean()
            u, s_ = tx.update(jax.grad(loss)(p_), s_, p_)
            return (optax.apply_updates(p_, u), s_), None
        perms = jnp.stack([jax.random.permutation(kk, NA) for kk in jax.random.split(k, nEp)]).reshape(nEp * nMB, NA // nMB)
        p1 = jax.lax.scan(mb, (params, s0), perms)[0][0]
        return ravel_pytree(p1)[0] - flat0

    @jax.jit
    def dchunk(k):
        k1, k2 = jax.random.split(k)
        o, done, av, _, _, _, act, r, _, term, f, dh = rollout(k1, rp)
        r_l = lrd_reward(dh, r, term)

        def gae(rr, v):  # MAPPO: delta_t = r_t + gamma (1 - term_t) V_t+1 - V_t, V_T bootstraps; lambda-sum restarts at T
            dl = rr[:T] + gamma * (1.0 - term[:T, ..., None]) * v[1:T + 1] - v[:T]
            return rtg(dl, term[:T], gamma * lam)
        advs = (gae(jnp.broadcast_to(r[..., None], r_l.shape), rnet.apply(vps[gi][0], f)), gae(r_l, rnet.apply(vps[gi][1], f)))
        res = []
        for b in range(2):
            e = slice(b * n, (b + 1) * n)
            xs = (cols(o[:, e]), cols(done[:, e]), cols(av[:, e]), cols(act[:T, e]))
            kb = jax.random.fold_in(k2, b)  # same permutations for team and LRD (paired)
            res.append(jnp.stack([ppo_delta(kb, *xs, cols(A_[:, e]), s0) for s0 in (opt0, opt0z) for A_ in advs]))
        return jnp.stack(res)  # (2 batches, 4 signals, P)

    sigs = ("team_gae", "lrd_gae", "team_gae_mu0", "lrd_gae_mu0")
    D, dots = [], {t: [] for t, _ in DISCS}
    Ev, Lep = args.dtheta_eval, int(raw_env.max_steps)

    @jax.jit
    def ep_returns(flatp, k):  # first-episode team return (undiscounted, gamma-discounted) of Ev envs from reset, actor flatp
        p_ = unravel(flatp)

        def step_p(h, ob, dn, st):
            o_ = obs_norm(jnp.stack([ob[a] for a in agents]))
            av_ = (lambda d: jnp.stack([d[a] for a in agents]))(env.get_avail_actions(st))
            h2, pi = net.apply(p_, h, (o_[None], dn[None], av_[None]))
            return h2, pi.logits[0]
        k0, k = jax.random.split(k)
        obs, st = jax.vmap(env.reset)(jax.random.split(k0, Ev))

        def b(c, _):
            obs, st, h, dn, alive, disc, k = c
            k, ka, ks = jax.random.split(k, 3)
            h2, lg = jax.vmap(step_p)(h, obs, dn, st)
            obs2, st2, r, _, term, dn2 = jax.vmap(env_step)(jax.random.split(ks, Ev), st, jax.random.categorical(ka, lg))
            return (obs2, st2, h2, dn2, alive * (1.0 - term), disc * gamma, k), (alive * r, disc * alive * r)
        c0 = (obs, st, jnp.zeros((Ev, N, H)), jnp.zeros((Ev, N), bool), jnp.ones(Ev), jnp.float32(1.0), k)
        ru, rd = jax.lax.scan(b, c0, None, Lep)[1]
        return ru.sum(0).mean(), rd.sum(0).mean()
    EVR = []  # per batch: (policies theta0 + 4 updates, 2 return types)
    Rc64 = [r_[5].astype(np.float64) for r_ in refs]
    for c in range(args.dtheta):
        key, k = jax.random.split(key)
        d = np.asarray(dchunk(k), np.float32).reshape(-1, len(sigs), flat0.size)  # (batches, signals, P)
        D.append(d)
        if Ev:  # common random numbers: the same reset and sampling keys for theta0 and every updated actor of this batch
            for bi in range(len(d)):
                key, ke = jax.random.split(key)
                EVR.append([[float(z) for z in ep_returns(jnp.asarray(flat0 + dd), ke)] for dd in [np.zeros_like(d[bi, 0])] + list(d[bi])])
        for (t, _), R64 in zip(DISCS, Rc64):
            dots[t].append(np.einsum("bsp,cp->bsc", d.astype(np.float64), R64))  # . reference chunk means
        if c % 8 == 0 or c == args.dtheta - 1:
            print(f"dtheta chunk {c}/{args.dtheta} [{time.time() - t0:.0f}s]", flush=True)
    D = np.concatenate(D)
    sq = (D.astype(np.float64) ** 2).sum(-1)  # (B, S)
    res = dict(batches=len(D), norm=dict(zip(sigs, np.sqrt(sq).mean(0).tolist())),
               cos_team_lrd=float(np.mean((D[:, 0].astype(np.float64) * D[:, 1]).sum(-1) / np.sqrt(sq[:, 0] * sq[:, 1]))),
               cos_team_lrd_mu0=float(np.mean((D[:, 2].astype(np.float64) * D[:, 3]).sum(-1) / np.sqrt(sq[:, 2] * sq[:, 3]))))
    from scipy.stats import t as tdist
    tq = lambda x: tdist.ppf(0.975, len(x) - 1) * np.std(x, ddof=1) / np.sqrt(len(x))  # 95% half width over independent batches
    for (t, _), r_ in zip(DISCS, refs):
        Dt = np.concatenate(dots[t])  # (B, S, Cr)
        h_ = Dt.shape[-1] // 2
        rr = float(r_[1] @ r_[2])  # ||E g||^2 estimate from independent halves
        proj = Dt.mean(-1)  # dtheta . rbar (chunk halves weighted equally only if even; fine for Cr >> 1)
        cos = proj / np.sqrt(sq * max(rr, 1e-300))
        dlt, dlz = cos[:, 1] - cos[:, 0], cos[:, 3] - cos[:, 2]
        res[t] = dict(ref_norm2=rr, proj=dict(zip(sigs, proj.mean(0).tolist())), cos=dict(zip(sigs, cos.mean(0).tolist())),
                      cos_lrd_minus_team=float(dlt.mean()), cos_lrd_minus_team_hw=float(tq(dlt)),
                      cos_lrd_minus_team_mu0=float(dlz.mean()), cos_lrd_minus_team_mu0_hw=float(tq(dlz)),
                      proj_ratio_lrd_over_team=float(proj[:, 1].mean() / proj[:, 0].mean()),
                      proj_ratio_lrd_over_team_mu0=float(proj[:, 3].mean() / proj[:, 2].mean()),
                      half_split_cos=[(Dt[:, :, :h_].mean(-1) / np.sqrt(sq * max(rr, 1e-300))).mean(0).tolist(),
                                      (Dt[:, :, h_:].mean(-1) / np.sqrt(sq * max(rr, 1e-300))).mean(0).tolist()])
        print(f"dtheta [{t}] full state: cos team {res[t]['cos']['team_gae']:.4f} lrd {res[t]['cos']['lrd_gae']:.4f}  lrd - team "
              f"{dlt.mean():+.4f} +- {tq(dlt):.4f}  proj ratio {res[t]['proj_ratio_lrd_over_team']:.2f} | momentum reset: cos team "
              f"{res[t]['cos']['team_gae_mu0']:.4f} lrd {res[t]['cos']['lrd_gae_mu0']:.4f}  lrd - team {dlz.mean():+.4f} +- {tq(dlz):.4f}  "
              f"proj ratio {res[t]['proj_ratio_lrd_over_team_mu0']:.2f}  (reference halves: {np.round(res[t]['half_split_cos'], 4).tolist()})", flush=True)
    if Ev:
        E_ = np.array(EVR)  # (B, 5 policies, 2)
        pol = ("theta0",) + sigs
        res["eval"] = dict(episodes_per_policy=Ev, mean={p_: E_[:, i].mean(0).tolist() for i, p_ in enumerate(pol)})
        for lab, a_, b_ in (("lrd_minus_team", 2, 1), ("lrd_minus_team_mu0", 4, 3), ("team_minus_theta0", 1, 0), ("lrd_minus_theta0", 2, 0)):
            dd = E_[:, a_] - E_[:, b_]
            res["eval"][lab] = dict(undisc=[float(dd[:, 0].mean()), float(tq(dd[:, 0]))], disc=[float(dd[:, 1].mean()), float(tq(dd[:, 1]))],
                                    frac_pos_undisc=float((dd[:, 0] > 0).mean()))
            print(f"dtheta eval {lab}: undiscounted {dd[:, 0].mean():+.4f} +- {tq(dd[:, 0]):.4f}  discounted {dd[:, 1].mean():+.4f} +- "
                  f"{tq(dd[:, 1]):.4f}  positive in {(dd[:, 0] > 0).mean():.2f} of batches", flush=True)
    print(f"dtheta |update| " + "  ".join(f"{k} {v:.3g}" for k, v in res["norm"].items())
          + f"  cos(team, lrd) full {res['cos_team_lrd']:.3f} momentum reset {res['cos_team_lrd_mu0']:.3f}", flush=True)
    if args.out:
        np.savez(args.out.replace(".json", "_dtheta.npz"), **{f"dots_{t}": np.concatenate(v) for t, v in dots.items()}, sq=sq, dtheta=D,
                 eval_returns=np.array(EVR) if Ev else np.zeros(0))
    return res


if __name__ == "__main__":
    import sys
    if "--selftest" in sys.argv:
        _selftest(); print("selftest ok")
    else:
        main()
