"""Candidates 1 (HL-Gauss centralized critic) and 2 (churn) on SMAX MAPPO-RNN.

Trains S seeds in parallel (vmap, independent init) with a given critic loss; optionally logs churn
(KL of the policy on an off-minibatch reference set per minibatch update) and on-batch KL.
usage: python dyn_smax.py --map 10m_vs_11m --critic hlgauss --seeds 0 1 2 3 4 5 6 7 --churn --out results/dyn_10m_vs_11m_hlgauss.json
"""
import argparse
import json
import time

import jax
import jax.numpy as jnp
import flax
import numpy as np
import yaml

import mappo_fed as fed
from smax_masks import make_wrapper

p = argparse.ArgumentParser()
p.add_argument("--map", required=True)
p.add_argument("--critic", choices=["mse", "hlgauss"], default="mse")
p.add_argument("--critic-input", choices=["state", "local"], default="state",
               help="local: IPPO-style critic on the agent's own (actor) observation + one-hot id; team reward or --lrd only")
p.add_argument("--seeds", type=int, nargs="+", default=list(range(8)))
p.add_argument("--cond", default="actnorm")
p.add_argument("--steps", type=float, default=1e7)
p.add_argument("--churn", action="store_true")
p.add_argument("--diag", action="store_true")
p.add_argument("--fix", nargs="*", default=[], choices=["ws", "obs", "dead", "novclip"])
p.add_argument("--ent", type=float, default=0.0)
p.add_argument("--lr", type=float, default=None, help="PPO learning rate (default: the yaml value 2e-3)")
p.add_argument("--epochs", type=int, default=None, help="PPO epochs per update (default: the yaml value 4)")
p.add_argument("--value-norm", action="store_true", help="critic on returns normalised by running statistics")
p.add_argument("--gsnr", action="store_true")
p.add_argument("--envs", type=int, default=None, help="override NUM_ENVS (batch size per update)")
p.add_argument("--credit", choices=["none", "step", "td", "gpae", "coma"], default="none", help="gpae: GPAE per-agent advantage (Kim et al. 2026); coma: COMA-style counterfactual advantage from a central Q")
p.add_argument("--env-shuffle", action="store_true", help="minibatches by env (implied by --credit)")
p.add_argument("--oracle", action="store_true", help="per-agent damage-split reward (credit upper bound)")
p.add_argument("--oracle-shuffle", action="store_true", help="control: give each agent another agent's damage")
p.add_argument("--lrd", action="store_true", help="learned additive per-agent reward decomposition")
p.add_argument("--prd", action="store_true", help="PRD-MAPPO-shared baseline (attention split of the team reward, V_i(s, a^-i); implies --credit td)")
p.add_argument("--prd-mask-dead", action="store_true", help="PRD: dead teammates get no attention and no reward share")
p.add_argument("--prd-scale", action="store_true", help="PRD: rescale the split so the agents' rewards average to the team reward")
p.add_argument("--prd-split", choices=["reward", "return"], default="reward", help="PRD: split each step's team reward (default) or the team lambda-return at s_t (paper Sec. 3.3 wording)")
p.add_argument("--dr", action="store_true", help="Dr.ReinforceR baseline: difference rewards from a learned R(s, a_joint)")
p.add_argument("--lidr", action="store_true", help="LIDR baseline: r + R(s,o_i,a_i) - max_a R(s,o_i,a)")
p.add_argument("--shapley", action="store_true", help="STAS baseline: JAX port of the official STAS reward model (runs/stas_official.py); each agent's reward is its STAS output")
p.add_argument("--rm-shap-m", type=int, default=8, help="--shapley: sampled agent orderings per joint sample")
p.add_argument("--rm-shap-chunk", type=int, default=128, help="--shapley: joint samples per lax.map chunk (memory use only, same estimator)")
p.add_argument("--rm-micro", type=int, default=1, help="--shapley: compute the STAS rewards in this many environment chunks (memory only)")
p.add_argument("--rm-stas-layers", type=int, default=3, help="--shapley: temporal encoder layers (official default 3; 3 layers with the official dropout 0.5 did not train here, R^2 ~ 0)")
p.add_argument("--rm-stas-mb", type=int, default=32, help="--shapley: environments per STAS reward-model minibatch (official: 256 trajectories of 25 steps)")
p.add_argument("--rm-gate", action="store_true", help="ablation: apply LRD's R^2 gate to --dr / --lidr (r_i = r + beta (r_i^method - r))")
p.add_argument("--rm-nonneg", action="store_true", help="LRD: non-negative credit (softplus)")
p.add_argument("--rm-null", action="store_true", help="LRD: the stop action gets zero credit")
p.add_argument("--rm-share", action="store_true", help="LRD: add the same-target attacker count (SMAX-specific)")
p.add_argument("--oracle-refined", action="store_true", help="oracle split only among allies that could hit (also the LRD diagnostic)")
p.add_argument("--rm-es", action="store_true", help="reward model: early stopping on 20% held-out envs (keep best step)")
p.add_argument("--rm-leaky", action="store_true", help="reward model: leaky ReLU")
p.add_argument("--rm-ln", action="store_true", help="reward model: LayerNorm before ReLU")
p.add_argument("--rm-tnorm", action="store_true", help="reward model: target normalization (predict reward / batch std)")
p.add_argument("--rm-norm", action="store_true", help="reward model: normalized MSE objective")
p.add_argument("--rm-steps", type=int, default=32, help="reward model Adam steps per update")
p.add_argument("--rm-width", type=int, default=None, help="reward model hidden units per layer (default 128; sensitivity analysis)")
p.add_argument("--rm-steps-auto", action="store_true", help="RM steps = NUM_ENVS*NUM_STEPS/128 (proportional to batch size)")
p.add_argument("--rm-stateonly", action="store_true", help="--lrd additive: credit sum_a pi(a|o_i) d_i(a) only, the state part of the share (own-action part removed)")
p.add_argument("--rm-pbstate", action="store_true", help="--lrd additive: own-action part of the share plus its state part as potential-based shaping, gamma (1 - done) Phi(o') - Phi(o)")
p.add_argument("--rm-actcenter", action="store_true", help="--lrd additive: credit d_i(a_i) - sum_a pi(a|o_i) d_i(a), the share with its state part under the policy removed")
p.add_argument("--rm-switch", type=float, default=None, help="--lrd ablation: beta = 0 from this fraction of the updates on")
p.add_argument("--rm-replace", action="store_true", help="with --lrd: DRD reward (1-beta) r + beta N d_i (final setting with --rm-beta 1 --rm-tfrac 0.25)")
p.add_argument("--rm-keepteam", action="store_true", help="control: r + beta (N-1) d_i, the own-share weight of DRD "
               "with the full team reward kept (teammates' shares and the rest are not removed)")
p.add_argument("--const-lr", action="store_true", help="ablation: no learning-rate annealing")
p.add_argument("--rm-beta", type=float, default=None, help="fixed beta for --lrd (default: clip(R^2, 0, 1))")
p.add_argument("--rm-headroom", type=float, default=None, help="--lrd: beta *= clip((1 - batch win rate) / TAU, 0, 1)")
p.add_argument("--rm-tfrac", type=float, default=None, help="--lrd: second factor of beta, clip((1 - u) / (1 - U0), 0, 1) with u = update / updates done before this update (paper: min{1, 2(1 - p)} for U0 = 0.5): 1 until fraction U0 of training, then linear, 0 at the end of training")
p.add_argument("--rm-anneal", dest="rm_tfrac", type=float, default=None, help=argparse.SUPPRESS)  # old name of --rm-tfrac, kept for earlier commands
p.add_argument("--actor-frac", type=float, default=1.0, help="actor loss uses only this fraction of envs")
p.add_argument("--critic-frac", type=float, default=1.0, help="critic loss uses only this fraction of envs")
p.add_argument("--mb-gather", action="store_true", help="gather each minibatch inside the update scan (same minibatches, less memory)")
p.add_argument("--official-hp", action="store_true", help="networks and PPO settings of the official GPAE code (LN nets, lr 5e-4, 5 epochs, 1 minibatch, grad clip 1.0)")
p.add_argument("--micro", type=int, default=1, help="split each minibatch into this many chunks and sum their gradients (same update, less memory)")
p.add_argument("--ckpt-every", type=int, default=0, help="save the actor every K updates to results/params/<out stem>_s<seed>_c<i>.msgpack")
p.add_argument("--ckpt-full", action="store_true", help="with --ckpt-every: also save actor/critic params + optimizer states to <...>_c<i>_state.msgpack")
p.add_argument("--bins", type=int, default=64)
p.add_argument("--vmin", type=float, default=-0.5)
p.add_argument("--vmax", type=float, default=3.0)
p.add_argument("--out", required=True)
args = p.parse_args()

config = yaml.safe_load(open("mappo_homogenous_rnn_smax.yaml"))
config.update(MAP_NAME=args.map, TOTAL_TIMESTEPS=args.steps, FED_H=0, FED_CRITIC=False, SHARED_INIT=False,
              CRITIC_LOSS=args.critic, HL_BINS=args.bins, HL_VMIN=args.vmin, HL_VMAX=args.vmax,
              MEASURE_CHURN=args.churn, DIAG=args.diag,
              FIX_WS="ws" in args.fix, FIX_OBS="obs" in args.fix, FIX_DEAD="dead" in args.fix, NO_VCLIP="novclip" in args.fix, ENT_COEF=args.ent, GRAD_SNR=args.gsnr)
if args.prd:
    args.credit = "td"
config.update(MB_GATHER=args.mb_gather, MICRO_BATCHES=args.micro, ACTOR_ENV_FRAC=args.actor_frac, CRITIC_ENV_FRAC=args.critic_frac, CREDIT=args.credit, PRD_SHARED=args.prd, PRD_MASK_DEAD=args.prd_mask_dead, PRD_SPLIT=args.prd_split, ORACLE_REWARD=args.oracle or args.oracle_shuffle, ORACLE_SHUFFLE=args.oracle_shuffle, LEARNED_RD=args.lrd or args.dr or args.lidr or args.shapley, RM_KIND="dr" if args.dr else "lidr" if args.lidr else "shapley" if args.shapley else "additive", RM_SHAP_M=args.rm_shap_m, RM_SHAP_CHUNK=args.rm_shap_chunk, RM_MICRO=args.rm_micro, RM_STAS_MB=args.rm_stas_mb, RM_STAS_LAYERS=args.rm_stas_layers, RM_BETA=args.rm_beta, RM_GATE=args.rm_gate, RM_NORM=args.rm_norm, RM_TNORM=args.rm_tnorm, RM_LN=args.rm_ln, RM_LEAKY=args.rm_leaky, RM_ES=args.rm_es, RM_STEPS=args.rm_steps, RM_STEPS_AUTO=args.rm_steps_auto, RM_NONNEG=args.rm_nonneg, RM_NULL=args.rm_null, RM_SHARE=args.rm_share, ORACLE_REFINED=args.oracle_refined,
              ENV_SHUFFLE=args.env_shuffle or args.credit != "none")
if args.envs:
    config["NUM_ENVS"] = args.envs
if args.official_hp:  # baselines/MAPPO/config/rnn_smax.yaml of github.com/kim-seongmin/GPAE (80f732d)
    config.update(NET_OFFICIAL=True, LR=5e-4, UPDATE_EPOCHS=5, NUM_MINIBATCHES=1, MAX_GRAD_NORM=1.0, ENT_COEF=0.0, CLIP_EPS=0.2, VF_COEF=0.5,
                  GAMMA=0.99, GAE_LAMBDA=0.95, ANNEAL_LR=True)
if args.lr is not None:
    config["LR"] = args.lr
if args.epochs is not None:
    config["UPDATE_EPOCHS"] = args.epochs
config["CKPT_EVERY"] = args.ckpt_every
config["CKPT_FULL"] = args.ckpt_full
config["CRITIC_INPUT"] = args.critic_input
if args.rm_actcenter:
    config["RM_ACTCENTER"] = True
if args.rm_stateonly:
    config["RM_STATEONLY"] = True
if args.prd_scale:
    config["PRD_SCALE"] = True
if args.rm_headroom is not None:
    config["RM_HEADROOM"] = args.rm_headroom
if args.rm_switch is not None:
    config["RM_SWITCH"] = args.rm_switch
if args.rm_replace:
    config["RM_REPLACE"] = True
if args.rm_keepteam:
    config["RM_KEEPTEAM"] = True
if args.const_lr:
    config["ANNEAL_LR"] = False
if args.rm_tfrac is not None:  # key only set when on
    if not args.lrd or not 0.0 <= args.rm_tfrac < 1.0:
        p.error("--rm-tfrac U0 needs --lrd and 0 <= U0 < 1")
    config["RM_TFRAC"] = args.rm_tfrac
if args.rm_width is not None:
    config["RM_WIDTH"] = args.rm_width
if args.rm_pbstate:
    config["RM_PBSTATE"] = True
if args.rm_actcenter and args.rm_stateonly:
    p.error("--rm-actcenter and --rm-stateonly are complementary; use one")
if args.value_norm:  # key only set when on, so the default config is unchanged
    config["VALUE_NORM"] = True
fed.SMAXWorldStateWrapper = make_wrapper(args.cond)
t0 = time.time()
out = jax.jit(jax.vmap(fed.make_train(config), axis_name="client"))(jnp.stack([jax.random.PRNGKey(s) for s in args.seeds]))
jax.block_until_ready(out)
m = {k: np.asarray(v) for k, v in out["metric"].items()}
if args.ckpt_every:  # leaves: (seed, n_ckpt, ...)
    stem = args.out.rsplit("/", 1)[-1].removesuffix(".json")
    for si, s in enumerate(args.seeds):
        for i in range(jax.tree.leaves(out["ckpts"])[0].shape[1]):
            ck = jax.tree.map(lambda x: x[si, i], out["ckpts"])
            with open(f"results/params/{stem}_s{s}_c{i}.msgpack", "wb") as fh:  # actor params (gref_smax.py --params)
                fh.write(flax.serialization.to_bytes(ck["actor"]["params"] if args.ckpt_full else ck))
            if args.ckpt_full:
                with open(f"results/params/{stem}_s{s}_c{i}_state.msgpack", "wb") as fh:
                    fh.write(flax.serialization.to_bytes(ck))
                json.dump({k: config[k] for k in ("NUM_UPDATES", "NUM_ENVS", "NUM_STEPS", "NUM_MINIBATCHES", "UPDATE_EPOCHS", "LR",
                                                  "ANNEAL_LR", "MAX_GRAD_NORM", "CLIP_EPS", "ENT_COEF", "TOTAL_TIMESTEPS", "CKPT_EVERY")}
                          | {"update": (i + 1) * args.ckpt_every}, open(f"results/params/{stem}_s{s}_c{i}_state.json", "w"))
final = np.nanmean(m["win_rate"][:, -20:], 1)
auc = np.nanmean(m["win_rate"], 1)
json.dump({"args": vars(args), "final": final.tolist(), "auc": auc.tolist(),
           "metric": {k: v.tolist() for k, v in m.items()}}, open(args.out, "w"))
msg = f"{args.map} {args.critic}{' critic_input=local' if args.critic_input == 'local' else ''} credit={args.credit}{' ORACLE' if args.oracle else ''}{' ORACLE_SHUFFLED' if args.oracle_shuffle else ''}{' LRD' if args.lrd else ''}{' ACTCENTER' if args.rm_actcenter else ''}{' STATEONLY' if args.rm_stateonly else ''}{f' TFRAC{args.rm_tfrac}' if args.rm_tfrac is not None else ''}{' PRD-shared' if args.prd else ''}{' maskdead' if args.prd_mask_dead else ''}{' split=return' if args.prd_split == 'return' else ''}{' DR' if args.dr else ''}{' LIDR' if args.lidr else ''}{' SHAPLEY' if args.shapley else ''}{f' rmmicro={args.rm_micro}' if args.rm_micro > 1 else ''}{' GATE' if args.rm_gate else ''}{' NONNEG' if args.rm_nonneg else ''}{' NULL' if args.rm_null else ''}{' SHARE' if args.rm_share else ''}{' REFINED' if args.oracle_refined else ''}{' NORM' if args.rm_norm else ''}{' TNORM' if args.rm_tnorm else ''}{' LN' if args.rm_ln else ''}{' LEAKY' if args.rm_leaky else ''}{' ES' if args.rm_es else ''}{f' rmsteps={args.rm_steps}' if args.rm_steps != 32 and not args.rm_steps_auto else ''}{' rmsteps=auto' if args.rm_steps_auto else ''}{f' beta={args.rm_beta}' if args.rm_beta is not None else ''}{' VALUENORM' if args.value_norm else ''} envshuf={config['ENV_SHUFFLE']} fix={'+'.join(args.fix) or 'none'} ent={args.ent}: final {final.mean():.3f}±{final.std():.3f} {np.round(final, 2).tolist()}  auc {auc.mean():.3f}"
if args.churn:
    U = m["churn_off"].shape[1]
    msg += "  churn_off/on by quarter " + str([round(float(m["churn_off"][:, i*U//4:(i+1)*U//4].mean() / m["churn_on"][:, i*U//4:(i+1)*U//4].mean()), 2) for i in range(4)])
print(msg + f"  [{time.time()-t0:.0f}s]", flush=True)
if args.diag:
    U = m["diag_ev"].shape[1]
    for k in sorted(k for k in m if k.startswith("diag_")):
        print(f"  {k:16s} " + " ".join(f"{m[k][:, i*U//4:(i+1)*U//4].mean():8.3f}" for i in range(4)), flush=True)
