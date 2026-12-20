"""MAPPO on MPE simple_spread with a pure team reward (local_ratio=0), N agents = N landmarks.
usage: python run_mpe.py --n 12 --seeds 0 1 2 3 [--lrd] --out results/spread12_team.json"""
import argparse, json, time
import jax, jax.numpy as jnp, numpy as np, yaml
import mappo_mpe as mp

p = argparse.ArgumentParser()
p.add_argument("--n", type=int, required=True)
p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3])
p.add_argument("--steps", type=float, default=2e7)
p.add_argument("--envs", type=int, default=None)
p.add_argument("--lrd", action="store_true")
p.add_argument("--cf-learned", action="store_true", help="lbf: difference rewards from a learned joint reward model")
p.add_argument("--cf-model", default="mlp", choices=["mlp", "entity"], help="joint reward model for --cf-learned")
p.add_argument("--cf-gate", action="store_true", help="--cf-learned: mix (1-b) team + b credit, b = clip(R2)")
p.add_argument("--cf-diag", action="store_true", help="lbf: log learned credit vs simulator counterfactual (extra env steps)")
p.add_argument("--cf-noise-mag", type=float, default=0.0, help="--cf-sim: multiplicative noise on non-zero credit")
p.add_argument("--cf-false-p", type=float, default=0.0, help="--cf-sim: rate of spurious credit on zero-effect agent-steps")
p.add_argument("--cf-false-rel", type=float, default=0.0, help="--cf-sim: spurious credit sized so that its expected squared error is this "
               "multiple of the squared exact credit at every step (magnitude noise with CV c has c^2)")
p.add_argument("--cf-bias-rel", type=float, default=0.0, help="--cf-sim: biased spurious credit, +ref|eps| on zero-effect "
               "agent-steps whose action is in --cf-bias-set, rate set at every step so that its expected squared error is this "
               "multiple of the squared exact credit (as --cf-false-rel, but one sign and action-correlated)")
p.add_argument("--cf-bias-set", default="load", choices=["load", "toward"], help="--cf-bias-rel: LOAD, or moves toward the "
               "nearest uncollected food")
p.add_argument("--cf-diag-cond", action="store_true", help="--lrd --cf-diag: conditional mean of the trained "
               "credit error on zero-effect agent-steps (per action, and its own-action part from the reward model over all actions)")
p.add_argument("--critic-local", action="store_true", help="review ablation: IPPO critic, "
               "each agent's critic reads only its own observation")
p.add_argument("--critic-feat", choices=["raw", "bin"], default="raw", help="lbf: bin = also give "
               "each agent's critic the relational input of the reward models (lbf_feat_bin of its own observation)")
p.add_argument("--actor-feat", choices=["raw", "bin"], default="raw", help="lbf: bin = also give "
               "the actor the relational input of the reward models; with --critic-feat bin every network reads it")
p.add_argument("--lean", action="store_true", help="same computation with less memory: critic inputs are rebuilt per "
               "minibatch instead of stored N times, LIDR's first layer sees each state once (equal up to float rounding)")
p.add_argument("--fast", action="store_true", help="the same computation arranged to run faster (implies --lean): GRU with a "
               "hand-written backward pass, first critic layer as a product per agent frequency, critic values computed after the rollout")
p.add_argument("--lr", type=float, default=None, help="PPO learning rate (default: the yaml value 2e-3)")
p.add_argument("--rm-feat", choices=["raw", "rel", "bin"], default="raw", help="--lrd on LBF: rel = reward-model input with "
               "positions scaled by the grid size plus offsets and Manhattan distances to self (mappo_mpe.lbf_feat_rel); bin = "
               "distances to self as one-hot bins, no absolute positions (mappo_mpe.lbf_feat_bin)")
p.add_argument("--rm-base", choices=["dr", "lidr", "stas"], default=None, help="--lrd on LBF: baseline credit "
               "instead of LRD (Dr.ReinforceR-style, LIDR-style MLP, STAS-style Shapley), same reward-model input (--rm-feat)")
p.add_argument("--rm-stas-layers", type=int, default=3, help="--rm-base stas: temporal encoder layers (official default 3; 3 layers with the official dropout 0.5 did not train here, R^2 ~ 0)")
p.add_argument("--rm-stas-mb", type=int, default=32, help="--rm-base stas: environments per STAS reward-model minibatch (official: 256 trajectories of 25 steps)")
p.add_argument("--rm-replace", action="store_true", help="with --lrd: DRD reward (1-beta) r + beta N d_i (final setting with --rm-beta 1 --rm-tfrac 0.25)")
p.add_argument("--rm-keepteam", action="store_true", help="control (as in SMAX): r + beta (N-1) d_i, the own-share weight of DRD "
               "with the full team reward kept (teammates' shares and the rest are not removed)")
p.add_argument("--rm-actcenter", action="store_true", help="--lrd additive: credit d_i(a_i) - sum_a pi(a|o_i) d_i(a)")
p.add_argument("--rm-headroom", type=float, default=None, help="--lrd --env lbf: beta *= clip((1 - batch collection rate) / TAU, 0, 1)")
p.add_argument("--rm-tfrac", type=float, default=None, help="--lrd additive: second factor of beta, clip((1 - u) / (1 - U0), 0, 1) with u = update / updates done before this update (paper: min{1, 2(1 - p)} for U0 = 0.5): 1 until fraction U0 of training, then linear, 0 at the end of training")
p.add_argument("--rm-anneal", dest="rm_tfrac", type=float, default=None, help=argparse.SUPPRESS)  # old name of --rm-tfrac, kept for earlier commands
p.add_argument("--rm-stateonly", action="store_true", help="--lrd additive: credit = state part sum_a pi(a|o_i) d(o_i, a) only")
p.add_argument("--rm-pbstate", action="store_true", help="--lrd additive: own-action part plus the state part as potential-based shaping, gamma (1 - done) Phi(o') - Phi(o)")
p.add_argument("--cf-event-gate", action="store_true", help="--cf-learned/--lrd: zero individual credit on zero-reward steps")
p.add_argument("--cf-sim", action="store_true", help="lbf: simulator difference rewards (team minus agent-noop counterfactual)")
p.add_argument("--prd", action="store_true", help="lbf: PRD-MAPPO-shared baseline (attention split of the team reward, as in runs/smax)")
p.add_argument("--prd-scale", action="store_true", help="--prd: rescale the split so the agents' rewards average to the team reward")
p.add_argument("--prd-split", default="reward", choices=["reward", "return", "none"], help="--prd: split each step's reward or the team "
               "lambda-return; none = control with the same critic and per-agent GAE but the team reward for every agent")
p.add_argument("--env", choices=["spread", "jaxnav", "lbf", "rware"], default="spread")
p.add_argument("--lbf-reward-scale", type=float, default=1.0, help="lbf: multiply env rewards (all methods alike)")
p.add_argument("--grid", type=int, default=None, help="lbf: grid size (default scales with n)")
p.add_argument("--oracle", action="store_true", help="jaxnav: train on the individual rewards (exact credit)")
p.add_argument("--rware-rows", type=int, default=1, help="rware: shelf rows (grid height = (height + 1) x rows + 2)")
p.add_argument("--rware-cols", type=int, default=3, help="rware: shelf columns, odd (grid width = 3 x cols + 1)")
p.add_argument("--rware-height", type=int, default=8, help="rware: shelf column height (1 x 3 x 8 = original tiny, 11 x 10)")
p.add_argument("--rware-queue", type=int, default=None, help="rware: requested shelves at any time (default N)")
p.add_argument("--rware-time-limit", type=int, default=500)
p.add_argument("--rware-reward-scale", type=float, default=1.0, help="rware: multiply env rewards (all methods alike)")
p.add_argument("--rm-skip-empty", action="store_true", help="reward model: no update on batches with zero team-reward variance")
p.add_argument("--rm-beta", type=float, default=None)
p.add_argument("--rm-es", action="store_true", help="reward model: early stopping on 20% held-out envs (keep best step)")
p.add_argument("--rm-leaky", action="store_true", help="reward model: leaky ReLU")
p.add_argument("--rm-ln", action="store_true", help="reward model: LayerNorm before ReLU")
p.add_argument("--rm-tnorm", action="store_true", help="reward model: target normalization (predict reward / batch std)")
p.add_argument("--rm-norm", action="store_true", help="reward model: normalized MSE objective (on for lbf)")
p.add_argument("--rm-lr", type=float, default=None, help="reward model Adam learning rate (default 1e-3)")
p.add_argument("--rm-clip", type=float, default=None, help="reward model global-norm gradient clip")
p.add_argument("--rm-steps-auto", action="store_true", help="RM steps = NUM_ENVS*NUM_STEPS/128 (proportional to batch size)")
p.add_argument("--rm-steps", type=int, default=None, help="Adam steps of the reward model per update (default 32)")
p.add_argument("--ckpt-fracs", type=float, nargs="+", default=None, help="(R4): save actor and critic params after these fractions of the updates to results/params/rev_<out stem>_s<seed>_c<i>.msgpack (no second rev_ prefix; dilution test)")
p.add_argument("--gpae", action="store_true", help="GPAE baseline (Kim et al., AAMAS 2026): per-agent critic V_i(s, pi_i, a^-i), ported from runs/smax")
p.add_argument("--out", required=True)
args = p.parse_args()
if args.env == "rware" and (args.cf_learned or args.cf_sim or args.cf_diag or args.prd):
    p.error("rware supports team reward, --lrd and --oracle (the LRD error decomposition is always on, exact credit = oracle)")

config = yaml.safe_load(open("mappo_homogenous_rnn_mpe.yaml"))
for k, v in config.items():  # PyYAML reads "2e-3" (no dot) as a string; hydra did not
    if isinstance(v, str):
        try:
            config[k] = float(v)
        except ValueError:
            pass
config.update(TOTAL_TIMESTEPS=args.steps, LEARNED_RD=args.lrd or args.cf_learned, CF_LEARNED=args.cf_learned, CF_MODEL=args.cf_model, RM_GATE_CF=args.cf_gate, RM_BETA=args.rm_beta,
              ENV_KWARGS=dict(num_agents=args.n, num_landmarks=args.n, local_ratio=0.0))
if args.env == "lbf":  # food count = agents, grid grows with N to keep density; full observability, levels 1-2
    config.update(ENV_NAME="lbf", INDIV_TO_TEAM=True, ORACLE_REWARD=args.oracle, CF_SIM=args.cf_sim, CF_EVENT_GATE=args.cf_event_gate, CF_NOISE_MAG=args.cf_noise_mag, CF_FALSE_P=args.cf_false_p, CF_FALSE_REL=args.cf_false_rel, CF_DIAG=args.cf_diag, RM_NORM=True, PRD_SHARED=args.prd, PRD_SPLIT=args.prd_split,
                  ENV_KWARGS=dict(num_agents=args.n, num_food=args.n, grid_size=args.grid or int(6 + 2 * args.n ** 0.5 * 2),
                                  reward_scale=args.lbf_reward_scale))
if args.env == "spread" and args.cf_sim:
    p.error("--cf-sim on spread: an action changes the velocity, so positions and the team reward move only from the next step; the one-step no-op counterfactual is 0 for every agent")
if args.env == "spread" and args.prd:  # every agent gets the same team reward, so its mean is the team reward
    config.update(INDIV_TO_TEAM=True, PRD_SHARED=args.prd, PRD_SPLIT=args.prd_split)
if args.env == "lbf" and (args.cf_bias_rel or args.cf_diag_cond):
    if args.cf_bias_rel and not args.cf_sim:
        p.error("--cf-bias-rel needs --cf-sim")
    if args.cf_bias_rel and (args.cf_noise_mag or args.cf_false_p or args.cf_false_rel):
        p.error("--cf-bias-rel is not combined with the other injections")
    if args.cf_diag_cond and not (args.lrd and args.cf_diag and not args.cf_learned):
        p.error("--cf-diag-cond needs --lrd --cf-diag (additive LRD)")
    config.update(CF_BIAS_REL=args.cf_bias_rel, CF_BIAS_SET=args.cf_bias_set, CF_DIAG_COND=args.cf_diag_cond)
if args.critic_feat != "raw":
    if args.env != "lbf":
        p.error("--critic-feat needs --env lbf")
    config["CRITIC_FEAT"] = args.critic_feat
if args.actor_feat != "raw":
    if args.env != "lbf":
        p.error("--actor-feat needs --env lbf")
    config["ACTOR_FEAT"] = args.actor_feat
if args.lr:
    config["LR"] = args.lr
if args.lean or args.fast:  # key absent by default
    config["LEAN"] = True
if args.fast:
    config["FAST"] = True
if args.critic_local:
    config["CRITIC_LOCAL"] = True
if args.rm_feat != "raw":
    if not (args.env == "lbf" and args.lrd and not args.cf_learned):
        p.error("--rm-feat needs --env lbf --lrd (per-agent reward model)")
    config["RM_FEAT"] = args.rm_feat
if args.rm_base:
    if not (args.env in ("lbf", "spread") and args.lrd) or args.cf_learned:
        p.error("--rm-base needs --env lbf or spread with --lrd and is not combined with --cf-learned")
    config["RM_BASE"] = args.rm_base
    config["RM_STAS_MB"] = args.rm_stas_mb
    config["RM_STAS_LAYERS"] = args.rm_stas_layers
if args.gpae:  # key absent by default
    if args.lrd or args.cf_learned or args.prd or args.cf_sim or args.oracle or args.env not in ("spread", "lbf"):
        p.error("--gpae is a team-reward baseline on spread or lbf (no --lrd, --prd, --cf-sim, --oracle)")
    config["GPAE"] = True
if args.rm_actcenter:
    config["RM_ACTCENTER"] = True
if args.prd_scale:
    config["PRD_SCALE"] = True
if args.rm_headroom is not None:
    if args.env != "lbf":
        p.error("--rm-headroom needs a success rate in [0, 1]; only --env lbf has one")
    config["RM_HEADROOM"] = args.rm_headroom
    config["RM_HEADROOM_DIV"] = args.lbf_reward_scale
if args.rm_tfrac is not None:  # key absent by default
    if not args.lrd or args.cf_learned or args.rm_base or not 0.0 <= args.rm_tfrac < 1.0:
        p.error("--rm-tfrac U0 needs additive --lrd (no --cf-learned/--rm-base) and 0 <= U0 < 1")
    config["RM_TFRAC"] = args.rm_tfrac
if args.rm_replace:
    if not args.lrd or args.cf_learned or args.rm_base:
        p.error("--rm-replace needs additive --lrd (no --cf-learned/--rm-base)")
    config["RM_REPLACE"] = True
if args.rm_keepteam:
    config["RM_KEEPTEAM"] = True
if args.rm_stateonly:
    config["RM_STATEONLY"] = True
if args.rm_pbstate:
    config["RM_PBSTATE"] = True
if args.env == "rware":  # sparse but additive: each delivery is made by one agent. Team reward = mean of the individual delivery
    # rewards (as for LBF), oracle = each agent's own; reward model as for LBF (RM_NORM). The exact credit for the LBF error
    # decomposition (diag_dose_*) is the individual reward, so it needs no counterfactual env steps (EXACT_CREDIT_ORACLE).
    config.update(ENV_NAME="rware", INDIV_TO_TEAM=True, ORACLE_REWARD=args.oracle, RM_NORM=True, EXACT_CREDIT_ORACLE=args.lrd,
                  ENV_KWARGS=dict(num_agents=args.n, shelf_rows=args.rware_rows, shelf_columns=args.rware_cols,
                                  column_height=args.rware_height, request_queue_size=args.rware_queue,
                                  time_limit=args.rware_time_limit, reward_scale=args.rware_reward_scale))
if args.env == "jaxnav":  # individual rewards from the env; the training code averages them into the team reward
    config.update(ENV_NAME="jaxnav", INDIV_TO_TEAM=True, ORACLE_REWARD=args.oracle,
                  ENV_KWARGS=dict(num_agents=args.n, act_type="Discrete", rew_lambda=1.0, fixed_lambda=True))
if args.rm_es:
    config["RM_ES"] = True
if args.rm_leaky:
    config["RM_LEAKY"] = True
if args.rm_ln:
    config["RM_LN"] = True
if args.rm_tnorm:
    config["RM_TNORM"] = True
if args.rm_norm:
    config["RM_NORM"] = True
if args.rm_lr:
    config["RM_LR"] = args.rm_lr
if args.rm_clip:
    config["RM_CLIP"] = args.rm_clip
if args.rm_steps_auto:
    config["RM_STEPS_AUTO"] = True
if args.rm_skip_empty:
    config["RM_SKIP_EMPTY"] = True
if args.rm_steps:
    config["RM_STEPS"] = args.rm_steps
if args.envs:
    config["NUM_ENVS"] = args.envs
if args.ckpt_fracs:
    _nu = int(config["TOTAL_TIMESTEPS"] // config["NUM_STEPS"] // config.get("NUM_ENVS"))
    config["CKPT_UPDATES"] = sorted({max(1, min(_nu, int(round(f * _nu)))) for f in args.ckpt_fracs})
t0 = time.time()
out = jax.jit(jax.vmap(mp.make_train(config)))(jnp.stack([jax.random.PRNGKey(s) for s in args.seeds]))
jax.block_until_ready(out)
m = {k: np.asarray(v) for k, v in out["metric"].items()}
div = args.lbf_reward_scale if args.env == "lbf" else args.n  # the log wrapper sums rewards over agents: for LBF that sum is the
# fraction of food collected (rewards are normalized), elsewhere it is N x the team reward
final = m["returns"][:, -20:].mean(1) / div
auc = m["returns"].mean(1) / div
if args.env == "rware":  # deliveries per episode, exact team total; weighted by finished episodes because with 500-step episodes
    # and 128-step rollouts some updates finish none (their logged return is 0)
    w, rr = m["ep_count"], m["team_returns"] / args.rware_reward_scale
    final = (rr * w)[:, -20:].sum(1) / np.maximum(w[:, -20:].sum(1), 1)
    auc = (rr * w).sum(1) / np.maximum(w.sum(1), 1)
json.dump({"args": {k: v for k, v in vars(args).items() if not (k == "ckpt_fracs" and v is None)}, "final": final.tolist(), "auc": auc.tolist(),  # team return
          
           "metric": {k: v.tolist() for k, v in m.items()}}, open(args.out, "w"))
if args.ckpt_fracs:
    import os, flax
    os.makedirs("results/params", exist_ok=True)
    _stem = os.path.splitext(os.path.basename(args.out))[0]
    _stem = _stem if _stem.startswith("rev_") else "rev_" + _stem
    for si, s in enumerate(args.seeds):
        for ci, u in enumerate(config["CKPT_UPDATES"]):
            ck = jax.tree.map(lambda x: np.asarray(x[si, ci]), out["ckpts"])
            with open(f"results/params/{_stem}_s{s}_c{ci}.msgpack", "wb") as fh:
                fh.write(flax.serialization.to_bytes(ck))
            json.dump(dict(update=u, num_updates=int(config["NUM_UPDATES"]), frac=u / config["NUM_UPDATES"], seed=s,
                           env_steps=u * config["NUM_ENVS"] * config["NUM_STEPS"], args=vars(args)),
                      open(f"results/params/{_stem}_s{s}_c{ci}.json", "w"))
    print(f"saved checkpoints at updates {config['CKPT_UPDATES']} -> results/params/{_stem}_s*_c*.msgpack", flush=True)
q = lambda a: " ".join(f"{a[:, i * a.shape[1] // 4:(i + 1) * a.shape[1] // 4].mean():8.3f}" for i in range(4))
if args.env == "rware":
    d5 = m["diag_deliv500"][:, -20:].mean(1)
    print(f"rware deliveries per 500 env-steps (last 20 updates): {d5.mean():.2f}±{d5.std():.2f}", flush=True)
print(f"{args.env} N={args.n} {'LRD' if args.lrd and not args.cf_learned else 'oracle' if args.oracle else 'prd-' + args.prd_split if args.prd else 'cf-sim' if args.cf_sim else 'cf-learned' if args.cf_learned else 'team'}: final team return {final.mean():.2f}±{final.std():.2f} "
      f"(per landmark {final.mean() / args.n:.3f})  [{time.time()-t0:.0f}s]", flush=True)
for k in sorted(k for k in m if k.startswith("diag_")):
    print(f"  {k:14s} {q(m[k])}", flush=True)
