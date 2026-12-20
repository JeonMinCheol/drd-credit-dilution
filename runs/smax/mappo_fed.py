"""
FedAvg variant (vmap over clients with axis_name="client"; config FED_H = average every H updates, 0 = never;
FED_CRITIC = also average the critic; shared network init across clients). Metrics returned, no wandb.
Based on PureJaxRL Implementation of IPPO, with changes to give a centralised critic.
"""

import jax
import jax.numpy as jnp
import flax.linen as nn
from flax import struct
import numpy as np
import optax
from flax.linen.initializers import constant, orthogonal
from typing import Sequence, NamedTuple, Any, Tuple, Union, Dict
import wandb
import functools
from flax.training.train_state import TrainState
import distrax
import hydra
from omegaconf import DictConfig, OmegaConf
from functools import partial

from jaxmarl.wrappers.baselines import SMAXLogWrapper, JaxMARLWrapper
from jaxmarl.environments.smax import map_name_to_scenario, HeuristicEnemySMAX
from jaxmarl.environments.smax.smax_env import MAP_NAME_TO_SCENARIO, Scenario
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from stas_official import STASOfficial, episode_pos_mask

# larger-N SMACv2-style maps, defined like SMAX's own smacv2_{5,10,20}_units (random unit types and positions)
for _n in (30, 40):
    MAP_NAME_TO_SCENARIO.setdefault(f"smacv2_{_n}_units", Scenario(jnp.zeros((2 * _n,), dtype=jnp.uint8), _n, _n, True, True))

class SMAXWorldStateWrapper(JaxMARLWrapper):
    """
    Provides a `"world_state"` observation for the centralised critic.
    world state observation of dimension: (num_agents, world_state_size)    
    """
    
    def __init__(self,
                 env: HeuristicEnemySMAX,
                 obs_with_agent_id=True,):
        super().__init__(env)
        self.obs_with_agent_id = obs_with_agent_id
        
        if not self.obs_with_agent_id:
            self._world_state_size = self._env.state_size
            self.world_state_fn = self.ws_just_env_state
        else:
            self._world_state_size = self._env.state_size + self._env.num_allies
            self.world_state_fn = self.ws_with_agent_id
            
    
    @partial(jax.jit, static_argnums=0)
    def reset(self,
              key):
        obs, env_state = self._env.reset(key)
        obs["world_state"] = self.world_state_fn(obs, env_state)
        return obs, env_state
    
    @partial(jax.jit, static_argnums=0)
    def step(self,
             key,
             state,
             action):
        obs, env_state, reward, done, info = self._env.step(
            key, state, action
        )
        obs["world_state"] = self.world_state_fn(obs, state)
        return obs, env_state, reward, done, info

    @partial(jax.jit, static_argnums=0)
    def ws_just_env_state(self, obs, state):
        #return all_obs
        world_state = obs["world_state"]
        world_state = world_state[None].repeat(self._env.num_allies, axis=0)
        return world_state
        
    @partial(jax.jit, static_argnums=0)
    def ws_with_agent_id(self, obs, state):
        #all_obs = jnp.array([obs[agent] for agent in self._env.agents])
        world_state = obs["world_state"]
        world_state = world_state[None].repeat(self._env.num_allies, axis=0)
        one_hot = jnp.eye(self._env.num_allies)
        return jnp.concatenate((world_state, one_hot), axis=1)
        
    def world_state_size(self):
   
        return self._world_state_size 

class ScannedRNN(nn.Module):
    @functools.partial(
        nn.scan,
        variable_broadcast="params",
        in_axes=0,
        out_axes=0,
        split_rngs={"params": False},
    )
    @nn.compact
    def __call__(self, carry, x):
        """Applies the module."""
        rnn_state = carry
        ins, resets = x
        #print('ins', ins)
        rnn_state = jnp.where(
            resets[:, np.newaxis],
            self.initialize_carry(ins.shape[0], ins.shape[1]),
            rnn_state,
        )
        new_rnn_state, y = nn.GRUCell(features=ins.shape[1])(rnn_state, ins)
        return new_rnn_state, y

    @staticmethod
    def initialize_carry(batch_size, hidden_size):
        # Use a dummy key since the default state init fn is just zeros.
        cell = nn.GRUCell(features=hidden_size)
        return cell.initialize_carry(jax.random.PRNGKey(0), (batch_size, hidden_size))


class ActorRNN(nn.Module):
    action_dim: Sequence[int]
    config: Dict

    @nn.compact
    def __call__(self, hidden, x):
        obs, dones, avail_actions = x
        if self.config.get("NET_OFFICIAL", False):
            # network of the official GPAE code (gpae_rnn_smax.py, rnn_smax.yaml): input LayerNorm, two Dense(128)+LayerNorm
            # +ReLU layers, GRU, linear logits; flax default initialisation
            h = nn.LayerNorm()(obs)
            for _ in range(2):
                h = nn.relu(nn.LayerNorm()(nn.Dense(self.config["GRU_HIDDEN_DIM"])(h)))
            hidden, h = ScannedRNN()(hidden, (h, dones))
            pi = distrax.Categorical(logits=nn.Dense(self.action_dim)(h) - ((1 - avail_actions) * 1e10))
            return hidden, pi
        embedding = nn.Dense(
            self.config["FC_DIM_SIZE"], kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0)
        )(obs)
        embedding = nn.relu(embedding)

        rnn_in = (embedding, dones)
        hidden, embedding = ScannedRNN()(hidden, rnn_in)

        actor_mean = nn.Dense(self.config["GRU_HIDDEN_DIM"], kernel_init=orthogonal(2), bias_init=constant(0.0))(
            embedding
        )
        actor_mean = nn.relu(actor_mean)
        actor_mean = nn.Dense(
            self.action_dim, kernel_init=orthogonal(0.01), bias_init=constant(0.0)
        )(actor_mean)
        unavail_actions = 1 - avail_actions
        action_logits = actor_mean - (unavail_actions * 1e10)

        pi = distrax.Categorical(logits=action_logits)

        return hidden, pi


class CriticRNN(nn.Module):
    config: Dict
    
    @nn.compact
    def __call__(self, hidden, x, return_logits=False):
        world_state, dones = x[0], x[1]
        actions = x[2] if len(x) > 2 else None
        if self.config.get("NET_OFFICIAL", False):
            # critic of the official GPAE code: LayerNorm on the inputs; MAPPO: Dense(128)+LN+ReLU twice; GPAE: state and
            # marginal joint-action vector (own one-hot replaced by pi_i, built as in marginal_actions) each Dense(64)+LN+ReLU,
            # concatenated, then Dense(128)+LN+ReLU; GRU; linear value. Materialises the N*A vector (fine at 5-10 units).
            H = self.config["GRU_HIDDEN_DIM"]
            ws = nn.LayerNorm()(world_state)
            if self.config.get("CREDIT", "none") == "gpae":
                N, A = self.config["N_AGENTS"], self.config["N_ACTIONS"]
                T_, C_ = actions.shape[:2]
                a1h = jax.nn.one_hot(actions, A).reshape(T_, N, C_ // N, A).transpose(0, 2, 1, 3)  # (T, E, N_j, A)
                pr = x[3].reshape(T_, N, C_ // N, A).transpose(0, 2, 1, 3)                      # (T, E, N_i, A)
                eye = jnp.eye(N, dtype=bool)[None, None, :, :, None]                           # (1, 1, N_i, N_j, 1)
                av = jnp.where(eye, pr[:, :, :, None, :], a1h[:, :, None, :, :])               # (T, E, N_i, N_j, A)
                av = av.reshape(T_, C_ // N, N, N * A).transpose(0, 2, 1, 3).reshape(T_, C_, N * A)  # agent-major columns
                av = nn.LayerNorm()(av)
                h = jnp.concatenate([nn.relu(nn.LayerNorm()(nn.Dense(H // 2)(ws))), nn.relu(nn.LayerNorm()(nn.Dense(H // 2)(av)))], -1)
                h = nn.relu(nn.LayerNorm()(nn.Dense(H)(h)))
            else:
                h = ws
                for _ in range(2):
                    h = nn.relu(nn.LayerNorm()(nn.Dense(H)(h)))
            hidden, h = ScannedRNN()(hidden, (h, dones))
            return hidden, jnp.squeeze(nn.Dense(1)(h), axis=-1)
        if self.config.get("CREDIT", "none") == "gpae":
            # GPAE (Kim et al., AAMAS 2026; official gpae_rnn_smax.py): one recurrent critic on (world state, joint action)
            # in which agent i's own one-hot action is replaced by its policy probabilities, so the output is the
            # per-agent value V_i(s, pi_i, a^{-i}); half the first layer embeds the state, half the action vector.
            # The action half is Dense on the flattened N*A joint-action vector, computed per agent slot (identical
            # function, no N*A input per column). Columns are agent-major within whole envs (ENV_SHUFFLE).
            N, A, H2 = self.config["N_AGENTS"], self.config["N_ACTIONS"], self.config["FC_DIM_SIZE"] // 2
            es = nn.relu(nn.Dense(H2, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0))(world_state))
            W = self.param("act_kernel", orthogonal(np.sqrt(2)), (N * A, H2)).reshape(N, A, H2)
            bias = self.param("act_bias", constant(0.0), (H2,))
            T_, C_ = actions.shape[:2]
            c = jnp.einsum("tnea,nah->tneh", jax.nn.one_hot(actions, A).reshape(T_, N, C_ // N, A), W)
            own = jnp.einsum("tnea,nah->tneh", x[3].reshape(T_, N, C_ // N, A), W)
            ea = nn.relu((c.sum(1, keepdims=True) - c + own + bias).reshape(T_, C_, H2))
            hidden, embedding = ScannedRNN()(hidden, (jnp.concatenate([es, ea], -1), dones))
            critic = nn.relu(nn.Dense(self.config["GRU_HIDDEN_DIM"], kernel_init=orthogonal(2), bias_init=constant(0.0))(embedding))
            return hidden, jnp.squeeze(nn.Dense(1, kernel_init=orthogonal(1.0), bias_init=constant(0.0))(critic), axis=-1)
        embedding = nn.Dense(
            self.config["FC_DIM_SIZE"], kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0)
        )(world_state)
        embedding = nn.relu(embedding)
        
        rnn_in = (embedding, dones)
        hidden, embedding = ScannedRNN()(hidden, rnn_in)
        
        critic = nn.Dense(self.config["GRU_HIDDEN_DIM"], kernel_init=orthogonal(2), bias_init=constant(0.0))(
            embedding
        )
        critic = nn.relu(critic)
        if self.config.get("CRITIC_LOSS", "mse") == "hlgauss":
            logits = nn.Dense(self.config["HL_BINS"], kernel_init=orthogonal(1.0), bias_init=constant(0.0))(critic)
            centers = jnp.linspace(self.config["HL_VMIN"], self.config["HL_VMAX"], self.config["HL_BINS"] + 1)
            centers = (centers[1:] + centers[:-1]) / 2
            value = (jax.nn.softmax(logits) * centers).sum(-1)
            return (hidden, value, logits) if return_logits else (hidden, value)
        critic = nn.Dense(1, kernel_init=orthogonal(1.0), bias_init=constant(0.0))(
            critic
        )
        value = jnp.squeeze(critic, axis=-1)
        if actions is None:
            return hidden, value
        if self.config.get("CREDIT", "none") == "coma":
            # COMA-style critic (Foerster et al., AAAI 2018): Q_i(s, a^{-i}, .) gives one value per action of agent i, so
            # the counterfactual baseline sum_c pi_i(c) Q_i(s, (c, a^{-i})) costs one forward pass. Input: the recurrent
            # embedding of the agent-specific world state (state + agent id) and a Dense layer on the teammates' joint
            # one-hot action with agent i's own slot zeroed (per-slot kernels, summed: no N*A input per column).
            N, A, H2 = self.config["N_AGENTS"], self.config["N_ACTIONS"], self.config["FC_DIM_SIZE"]
            W = self.param("coma_act_kernel", orthogonal(np.sqrt(2)), (N * A, H2)).reshape(N, A, H2)
            bias = self.param("coma_act_bias", constant(0.0), (H2,))
            T_, C_ = actions.shape[:2]
            c = jnp.einsum("tnea,nah->tneh", jax.nn.one_hot(actions, A).reshape(T_, N, C_ // N, A), W)  # agent j's slot
            ea = nn.relu((c.sum(1, keepdims=True) - c + bias).reshape(T_, C_, H2))                       # slots j != i
            hq = nn.relu(nn.Dense(self.config["GRU_HIDDEN_DIM"], kernel_init=orthogonal(2), bias_init=constant(0.0),
                                  name="coma_hq")(jnp.concatenate([embedding, ea], -1)))
            return hidden, value, nn.Dense(A, kernel_init=orthogonal(1.0), bias_init=constant(0.0), name="coma_q")(hq)
        # leave-one-out baseline b_i(s, a^{-i}): columns are agent-major (col = agent * E + env), so
        # reshape to (T, N, E) and give each agent the mean of its teammates' (embedding, action) tokens.
        # b_i never sees a_i, so it is a valid baseline for agent i.
        N = self.config["N_AGENTS"]
        a1h = jax.nn.one_hot(actions, self.config["N_ACTIONS"])
        tok = nn.relu(nn.Dense(self.config["FC_DIM_SIZE"], kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0))(
            jnp.concatenate([embedding, a1h], -1)))
        T_, C_ = tok.shape[:2]
        tok4 = tok.reshape(T_, N, C_ // N, -1)
        if self.config.get("PRD_SHARED", False):
            # PRD-MAPPO-shared (Kapoor et al., RLC 2024): agent i attends over teammates j != i. Weights come from state
            # embeddings only (so they do not depend on actions); values are teammates' (state, action) tokens.
            # Q_i(s, a) (whose attention defines relevance) sees each agent's LOCAL observation, as in the paper: on the
            # agent-specific world state (global) Q_i can predict the team return without looking at teammates, and its
            # attention stayed uniform (5u smoke: entropy 0.998). Shortcut: Q is feed-forward (the paper's is recurrent).
            # V_i(s, a^{-i}) = b head on the recurrent world-state trunk (own action never enters), with its own attention.
            eye = jnp.eye(N, dtype=bool)
            if self.config.get("PRD_MASK_DEAD", False):  # dead teammates (all-zero unit-type bits) cannot be attended to
                dead = (x[3][..., -6:].sum(-1) == 0).reshape(T_, N, C_ // N).transpose(0, 2, 1)  # (T, E, N_j)
                eye = eye | dead[:, :, None, :]

            def attend(nm, e):  # e (T, C, F) -> (T, E, N_i, N_j), rows sum to 1 over j != i, w_ii = 0
                e4 = e.reshape(T_, N, C_ // N, -1)
                q_ = nn.Dense(64, name=f"{nm}_q")(e4)
                k_ = nn.Dense(64, name=f"{nm}_k")(e4)
                lg = jnp.einsum("tieh,tjeh->teij", q_, k_) / 8.0
                return jax.nn.softmax(jnp.where(eye, -1e9, lg), -1)
            pool = lambda w, v4: jnp.einsum("teij,tjef->tief", w, v4).reshape(T_, C_, -1)
            loo = pool(attend("attn_v", embedding), tok4)
            eo = nn.relu(nn.Dense(self.config["FC_DIM_SIZE"], kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0),
                                  name="emb_q")(x[3]))  # local observation of each agent
            tq = nn.relu(nn.Dense(self.config["FC_DIM_SIZE"], kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0),
                                  name="tok_q")(jnp.concatenate([eo, a1h], -1)))
            wq = attend("attn_q", eo)
            hq = nn.relu(nn.Dense(self.config["GRU_HIDDEN_DIM"], kernel_init=orthogonal(2), bias_init=constant(0.0), name="hq")(
                jnp.concatenate([tq, pool(wq, tq.reshape(T_, N, C_ // N, -1))], -1)))
            q = jnp.squeeze(nn.Dense(1, kernel_init=orthogonal(1.0), bias_init=constant(0.0), name="q_out")(hq), axis=-1)
        else:
            loo = ((tok4.sum(1, keepdims=True) - tok4) / (N - 1)).reshape(T_, C_, -1)
        hb = nn.relu(nn.Dense(self.config["GRU_HIDDEN_DIM"], kernel_init=orthogonal(2), bias_init=constant(0.0))(
            jnp.concatenate([embedding, loo], -1)))
        b = jnp.squeeze(nn.Dense(1, kernel_init=orthogonal(1.0), bias_init=constant(0.0))(hb), axis=-1)
        if self.config.get("PRD_SHARED", False):  # attention rows per column (agent-major, like every other output)
            return hidden, value, b, q, wq.transpose(0, 2, 1, 3).reshape(T_, C_, N)
        return hidden, value, b


class RewardNet(nn.Module):
    """Per-agent contribution d_i = f(obs_i, a_i); trained so that sum_i d_i matches the team reward.
    With n_out = |A| it is the LIDR reward model R(s, o_i, .) instead (one team-reward estimate per action)."""
    n_out: int = 1
    nonneg: bool = False  # credit >= 0 (team reward is a sum of non-negative contributions, e.g. damage)
    ln: bool = False  # LayerNorm before each ReLU: keeps units alive (LBF N=16: 99% of layer-2 ReLUs died without it)
    leaky: bool = False  # leaky ReLU (slope 0.01): dead units still get gradient
    width: int = 128  # hidden units per layer (sensitivity analysis)

    @nn.compact
    def __call__(self, x):
        act = (lambda z: nn.relu(nn.LayerNorm()(z))) if self.ln else (nn.leaky_relu if self.leaky else nn.relu)
        h = act(nn.Dense(self.width)(x))
        h = act(nn.Dense(self.width)(h))
        out = nn.Dense(self.n_out, kernel_init=constant(0.0), bias_init=constant(-4.0 if self.nonneg else 0.0))(h)  # d_i ~ 0
        out = jax.nn.softplus(out) if self.nonneg else out
        return out.squeeze(-1) if self.n_out == 1 else out


class JointRewardNet(nn.Module):
    """Dr.ReinforceR baseline (Castellini et al. 2021): centralized reward model R(s, a_joint). The first layer is linear
    in per-agent action embeddings, so each counterfactual R(s, <c, a^-i>) costs one embedding swap."""
    n_agents: int
    n_actions: int

    def setup(self):
        self.emb = self.param("emb", nn.initializers.normal(0.1), (self.n_agents, self.n_actions, 128))
        self.ds, self.d1 = nn.Dense(128), nn.Dense(128)
        self.out = nn.Dense(1, kernel_init=constant(0.0), bias_init=constant(0.0))

    def _h0(self, s, a):  # s (..., D), a (..., N) int
        ea = self.emb[jnp.arange(self.n_agents), a]  # (..., N, H)
        return self.ds(s) + ea.sum(-2), ea

    def _head(self, h0):
        return self.out(nn.relu(self.d1(nn.relu(h0)))).squeeze(-1)

    def __call__(self, s, a):
        return self._head(self._h0(s, a)[0])

    def counterfactual(self, s, a):  # (..., N, A): R with agent i's action replaced by c
        h0, ea = self._h0(s, a)
        return self._head(h0[..., None, None, :] - ea[..., :, None, :] + self.emb)


class JointAttnRewardNet(nn.Module):
    """STAS/TAR2-style agent split, per step: a joint reward model R(o_1..N, a_1..N) predicts the team
    reward from all agents' (observation, action) tokens through self-attention across agents, mean-pooled (the joint
    model of decomp_offline.py, Supp. Table S13). The first layer is split into an observation part and an action
    embedding (same function class as Dense on [o_i, onehot(a_i)]) so Shapley coalitions reuse the observation part."""
    n_actions: int

    def setup(self):
        self.d_obs, self.emb_a = nn.Dense(128), nn.Embed(self.n_actions, 128)
        self.tok = nn.Dense(128)
        self.attn = nn.MultiHeadDotProductAttention(num_heads=4, qkv_features=128)
        self.d1, self.d2 = nn.Dense(128), nn.Dense(128)
        self.out = nn.Dense(1, kernel_init=constant(0.0), bias_init=constant(0.0))  # R = 0 at init, so the split starts at 0

    def embed_obs(self, o):  # (..., N, F) -> (..., N, 128)
        return self.d_obs(o)

    def from_emb(self, eo, a):  # eo (..., N, 128), a (..., N) int -> R (...)
        t = self.tok(nn.relu(eo + self.emb_a(a)))
        h = nn.relu(self.d1(t + self.attn(t, t))).mean(-2)  # mean over agents, as decomp_offline.JointNet
        return self.out(nn.relu(self.d2(h))).squeeze(-1)

    def __call__(self, o, a):
        return self.from_emb(self.embed_obs(o), a)


def hl_gauss_target(y, vmin, vmax, bins, sigma_ratio=0.75):
    """HL-Gauss (Imani & White 2018; Farebrother et al. 2024) categorical target for scalar y."""
    edges = jnp.linspace(vmin, vmax, bins + 1)
    sigma = sigma_ratio * (vmax - vmin) / bins
    y = jnp.clip(y, vmin, vmax)[..., None]
    cdf = jax.scipy.special.erf((edges - y) / (jnp.sqrt(2.0) * sigma))
    p = cdf[..., 1:] - cdf[..., :-1]
    return p / jnp.maximum(p.sum(-1, keepdims=True), 1e-8)

def make_obs_norm(env, config, cd_max=2.0):
    """FIX_OBS actor input: clip the unbounded SMAX weapon cooldown columns to [0, cd_max] and scale to [0, 1].
    Module level so analysis scripts feed saved actors exactly what they saw in training."""
    F_u, F_own = len(env.unit_features), len(env.own_features)
    n_other = env.num_allies + env.num_enemies - 1  # other units in an agent's obs (allies + enemies)
    assert n_other * F_u + F_own == env.observation_space(env.agents[0]).shape[0]
    cols = jnp.concatenate([jnp.arange(n_other) * F_u + env.unit_features.index("weapon_cooldown"),
                            jnp.array([n_other * F_u + 3])])
    if not config.get("FIX_OBS", False):
        return lambda o: o
    return lambda o: o.at[..., cols].set(jnp.clip(o[..., cols], 0.0, cd_max) / cd_max)


class Transition(NamedTuple):
    global_done: jnp.ndarray
    done: jnp.ndarray
    action: jnp.ndarray
    value: jnp.ndarray
    reward: jnp.ndarray
    log_prob: jnp.ndarray
    obs: jnp.ndarray
    world_state: jnp.ndarray
    info: jnp.ndarray
    avail_actions: jnp.ndarray
    bvalue: jnp.ndarray  # leave-one-out baseline b_i(s, a^{-i}) (= value when CREDIT is off)
    qvalue: jnp.ndarray = None  # PRD_SHARED: attention Q_i(s, a) of the team return
    attn: jnp.ndarray = None  # PRD_SHARED: Q's attention row w_i. over teammates (N per column, w_ii = 0)
    aprobs: jnp.ndarray = None  # GPAE: behaviour policy probabilities pi_i(.|o_i) (the critic's own-action input)


def batchify(x: dict, agent_list, num_actors):
    x = jnp.stack([x[a] for a in agent_list])
    #print('batchify', x.shape)
    return x.reshape((num_actors, -1))


def unbatchify(x: jnp.ndarray, agent_list, num_envs, num_actors):
    x = x.reshape((num_actors, num_envs, -1))
    return {a: x[i] for i, a in enumerate(agent_list)}


def make_train(config):
    scenario = map_name_to_scenario(config["MAP_NAME"])
    env = HeuristicEnemySMAX(scenario=scenario, **config["ENV_KWARGS"])
    config["NUM_ACTORS"] = env.num_agents * config["NUM_ENVS"]
    config["NUM_UPDATES"] = (
        config["TOTAL_TIMESTEPS"] // config["NUM_STEPS"] // config["NUM_ENVS"]
    )
    config["MINIBATCH_SIZE"] = (
        config["NUM_ACTORS"] * config["NUM_STEPS"] // config["NUM_MINIBATCHES"]
    )
    config["CLIP_EPS"] = (
        config["CLIP_EPS"] / env.num_agents
        if config["SCALE_CLIP_EPS"]
        else config["CLIP_EPS"]
    )

    # FIX_WS: raw SMAX world state has positions in map units (0..32), raw cooldowns, raw unit-type ints
    F_own = len(env.own_features)
    n_units = env.state_size // (F_own + 2)
    unit_scale = np.ones(F_own, np.float32)
    unit_scale[1], unit_scale[2] = 1.0 / env.map_width, 1.0 / env.map_height
    # weapon_cooldown is NOT bounded below in SMAX: it keeps decreasing by time_per_step while a unit does not
    # attack (reaches about -50 late in an episode). Clip to [0, CD_MAX] then scale to [0, 1].
    CD_MAX = 2.0
    ws_scale = np.concatenate([np.tile(unit_scale, n_units), np.ones(n_units, np.float32),
                               np.full(n_units, 1.0 / (env.unit_type_bits - 1), np.float32)])
    ws_scale = jnp.asarray(ws_scale)
    ws_cd_cols = jnp.arange(n_units) * F_own + 3
    def cd_norm(x, cols):
        return x.at[..., cols].set(jnp.clip(x[..., cols], 0.0, CD_MAX) / CD_MAX)

    def ws_norm(ws):
        if not config.get("FIX_WS", False):
            return ws
        ws = cd_norm(ws, ws_cd_cols)
        return ws.at[..., :ws_scale.shape[0]].multiply(ws_scale)

    obs_norm = make_obs_norm(env, config)

    CREDIT = config.get("CREDIT", "none")  # none | step (LOO baseline at t only) | td (per-agent GAE on b) | gpae | coma
    assert CREDIT in ("none", "step", "td", "gpae", "coma")
    COMA = CREDIT == "coma"
    if CREDIT != "none":
        assert config.get("CRITIC_LOSS", "mse") == "mse" and config.get("ENV_SHUFFLE", False), "credit needs mse + ENV_SHUFFLE"
        assert config["NUM_ENVS"] % config["NUM_MINIBATCHES"] == 0
    config["N_AGENTS"] = env.num_agents
    PRD = config.get("PRD_SHARED", False)  # PRD-MAPPO-shared baseline: attention split of the team reward + soft relevance
    assert not PRD or CREDIT == "td", "PRD_SHARED uses the per-agent GAE on V_i(s, a^{-i}) (CREDIT=td)"
    LRD = config.get("LEARNED_RD", False)  # learned additive per-agent reward decomposition
    assert not (PRD and (LRD or config.get("ORACLE_REWARD", False)))
    if config.get("RM_STEPS_AUTO", False):  # RM gradient steps proportional to the batch size (one per 128 transitions)
        config["RM_STEPS"] = max(1, config["NUM_ENVS"] * config["NUM_STEPS"] // 128)
    DR = LRD and config.get("RM_KIND", "additive") == "dr"  # same plumbing, Dr.ReinforceR difference rewards instead
    LIDR = LRD and config.get("RM_KIND", "additive") == "lidr"  # same plumbing, LIDR rewards (Yang et al. 2023)
    SHAP = LRD and config.get("RM_KIND", "additive") == "shapley"
    assert not (COMA and (LRD or PRD or config.get("ORACLE_REWARD", False)))
    assert not (LRD and (config.get("ORACLE_REWARD", False) or config["FED_H"] > 0))
    config["N_ACTIONS"] = env.action_space(env.agents[0]).n
    # CRITIC_INPUT "local" (IPPO-style critic): each agent's critic input is its own actor observation (after the obs
    # wrapper and FIX_OBS, i.e. exactly what the actor sees) plus its one-hot agent id, instead of the world state.
    # Supported with the team reward (optionally ORACLE_REWARD) and LRD; the other credit options need the global state.
    assert config.get("CRITIC_INPUT", "state") in ("state", "local"), config.get("CRITIC_INPUT")
    LOCAL_CRITIC = config.get("CRITIC_INPUT", "state") == "local"
    if LOCAL_CRITIC:
        assert CREDIT == "none" and not PRD and not DR and not LIDR, \
            "CRITIC_INPUT=local supports the team reward and LRD only (not --credit, --prd, --dr, --lidr)"
        local_ids = jnp.repeat(jnp.eye(env.num_agents), config["NUM_ENVS"], axis=0)  # agent-major columns: agent * E + env
        critic_in_size = env.observation_space(env.agents[0]).shape[0] + env.num_agents
        local_critic_in = lambda o: jnp.concatenate([o, local_ids], -1)  # o: (NUM_ACTORS, obs) after obs_norm
    # VALUE_NORM: ValueNorm of MAPPO (Yu et al. 2022). The critic predicts returns normalised
    # by running statistics of the GAE targets: debiased EMA of their mean and mean square (beta VALUE_NORM_BETA, MAPPO's
    # 0.99999, i.e. close to an equal-weight average over all updates), variance floor 1e-2, updated once per PPO update
    # with the whole batch. Values are de-normalised for GAE and the diagnostics; the critic loss and its value clipping
    # are in normalised units. Team critic with the MSE loss only (team reward, oracle, LRD).
    VALUE_NORM = config.get("VALUE_NORM", False)
    if VALUE_NORM:
        assert CREDIT == "none" and not PRD and config.get("CRITIC_LOSS", "mse") == "mse", "VALUE_NORM: team mse critic only"
        vn_beta = config.get("VALUE_NORM_BETA", 0.99999)

        def vn_stats(vn):  # vn = [running mean, running mean square, debiasing term]
            d = jnp.maximum(vn[2], 1e-5)
            mu = vn[0] / d
            return mu, jnp.sqrt(jnp.maximum(vn[1] / d - mu * mu, 1e-2))

        def vn_update(vn, x):
            return jnp.stack([vn_beta * vn[0] + (1.0 - vn_beta) * x.mean(),
                              vn_beta * vn[1] + (1.0 - vn_beta) * jnp.square(x).mean(),
                              vn_beta * vn[2] + (1.0 - vn_beta)])
    env = SMAXWorldStateWrapper(env, config["OBS_WITH_AGENT_ID"])
    env = SMAXLogWrapper(env)

    def linear_schedule(count):
        frac = (
            1.0
            - (count // (config["NUM_MINIBATCHES"] * config["UPDATE_EPOCHS"]))
            / config["NUM_UPDATES"]
        )
        return config["LR"] * frac

    def train(rng):
        # INIT NETWORK
        actor_network = ActorRNN(env.action_space(env.agents[0]).n, config=config)
        critic_network = CriticRNN(config=config)
        rng, _rng_actor, _rng_critic = jax.random.split(rng, 3)
        if config.get("SHARED_INIT", True):
            _rng_actor, _rng_critic = jax.random.split(jax.random.PRNGKey(config.get("INIT_SEED", 0)))  # shared init
        ac_init_x = (
            jnp.zeros((1, config["NUM_ENVS"], env.observation_space(env.agents[0]).shape[0])),
            jnp.zeros((1, config["NUM_ENVS"])),
            jnp.zeros((1, config["NUM_ENVS"], env.action_space(env.agents[0]).n)),
        )
        ac_init_hstate = ScannedRNN.initialize_carry(config["NUM_ENVS"], config["GRU_HIDDEN_DIM"])
        actor_network_params = actor_network.init(_rng_actor, ac_init_hstate, ac_init_x)
        cr_init_x = (
            jnp.zeros((1, config["NUM_ENVS"], critic_in_size if LOCAL_CRITIC else env.world_state_size(),)),  
            jnp.zeros((1, config["NUM_ENVS"])),
        )
        cr_init_hstate = ScannedRNN.initialize_carry(config["NUM_ENVS"], config["GRU_HIDDEN_DIM"])
        if CREDIT != "none":  # one env worth of columns so the agent reshape is valid
            nA_ = config["N_AGENTS"]
            cr_init_x = (jnp.zeros((1, nA_, env.world_state_size())), jnp.zeros((1, nA_)), jnp.zeros((1, nA_), jnp.int32))
            if PRD:  # Q's input: each agent's local observation
                cr_init_x = cr_init_x + (jnp.zeros((1, nA_, env.observation_space(env.agents[0]).shape[0])),)
            if CREDIT == "gpae":  # own policy probabilities
                cr_init_x = cr_init_x + (jnp.zeros((1, nA_, config["N_ACTIONS"])),)
            cr_init_hstate = ScannedRNN.initialize_carry(nA_, config["GRU_HIDDEN_DIM"])
        critic_network_params = critic_network.init(_rng_critic, cr_init_hstate, cr_init_x)
        
        if config["ANNEAL_LR"]:
            actor_tx = optax.chain(
                optax.clip_by_global_norm(config["MAX_GRAD_NORM"]),
                optax.adam(learning_rate=linear_schedule, eps=1e-5),
            )
            critic_tx = optax.chain(
                optax.clip_by_global_norm(config["MAX_GRAD_NORM"]),
                optax.adam(learning_rate=linear_schedule, eps=1e-5),
            )
        else:
            actor_tx = optax.chain(
                optax.clip_by_global_norm(config["MAX_GRAD_NORM"]),
                optax.adam(config["LR"], eps=1e-5),
            )
            critic_tx = optax.chain(
                optax.clip_by_global_norm(config["MAX_GRAD_NORM"]),
                optax.adam(config["LR"], eps=1e-5),
            )
        actor_train_state = TrainState.create(
            apply_fn=actor_network.apply,
            params=actor_network_params,
            tx=actor_tx,
        )
        critic_train_state = TrainState.create(
            apply_fn=critic_network.apply,
            params=critic_network_params,
            tx=critic_tx,
        )
        if LRD:
            rng, _rng_rm = jax.random.split(rng)
            if DR:
                reward_net = JointRewardNet(config["N_AGENTS"], config["N_ACTIONS"])
                rm_x0 = (jnp.zeros((1, env.world_state_size())), jnp.zeros((1, config["N_AGENTS"]), jnp.int32))
            elif LIDR:
                reward_net = RewardNet(config["N_ACTIONS"])
                rm_x0 = (jnp.zeros((1, env.world_state_size() + env.observation_space(env.agents[0]).shape[0])),)
            elif SHAP:
                reward_net = STASOfficial(config["N_AGENTS"], config["N_ACTIONS"], layers=config.get("RM_STAS_LAYERS", 3), max_len=config["NUM_STEPS"])
                rm_x0 = (jnp.zeros((1, config["N_AGENTS"], 2, env.observation_space(env.agents[0]).shape[0])),
                         jnp.zeros((1, config["N_AGENTS"], 2), jnp.int32), jnp.zeros((1, 2), jnp.int32), jnp.ones((1, 2, 2)))
            else:
                reward_net = RewardNet(nonneg=config.get("RM_NONNEG", False), ln=config.get("RM_LN", False), leaky=config.get("RM_LEAKY", False), width=config.get("RM_WIDTH", 128))
                rm_x0 = (jnp.zeros((1, env.observation_space(env.agents[0]).shape[0] + config["N_ACTIONS"]
                                    + (3 if config.get("RM_SHARE", False) else 0))),)
            _rm_key = ({"params": _rng_rm, "coalition": jax.random.fold_in(_rng_rm, 1), "dropout": jax.random.fold_in(_rng_rm, 2)}
                       if SHAP else _rng_rm)
            rm_train_state = TrainState.create(apply_fn=reward_net.apply, params=reward_net.init(_rm_key, *rm_x0),
                                               tx=optax.chain(optax.add_decayed_weights(1e-5), optax.adam(5e-4)) if SHAP  # official STAS: Adam(lr 5e-4, weight_decay 1e-5)
                                               else optax.adam(config.get("RM_LR", 1e-3)))

        # INIT ENV
        rng, _rng = jax.random.split(rng)
        reset_rng = jax.random.split(_rng, config["NUM_ENVS"])
        obsv, env_state = jax.vmap(env.reset, in_axes=(0,))(reset_rng)
        ac_init_hstate = ScannedRNN.initialize_carry(config["NUM_ACTORS"], 128)
        cr_init_hstate = ScannedRNN.initialize_carry(config["NUM_ACTORS"], 128)

        # TRAIN LOOP
        def _update_step(update_runner_state, unused):
            # COLLECT TRAJECTORIES
            runner_state, update_steps = update_runner_state
            
            def _env_step(runner_state, unused):
                train_states, env_state, last_obs, last_done, hstates, rng = runner_state

                # SELECT ACTION
                rng, _rng = jax.random.split(rng)
                avail_actions = jax.vmap(env.get_avail_actions)(env_state.env_state)
                avail_actions = jax.lax.stop_gradient(
                    batchify(avail_actions, env.agents, config["NUM_ACTORS"])
                )
                obs_batch = obs_norm(batchify(last_obs, env.agents, config["NUM_ACTORS"]))
                ac_in = (
                    obs_batch[np.newaxis, :],
                    last_done[np.newaxis, :],
                    avail_actions,
                )
                #print('env step ac in', ac_in)
                ac_hstate, pi = actor_network.apply(train_states[0].params, hstates[0], ac_in)
                action = pi.sample(seed=_rng)
                log_prob = pi.log_prob(action)
                env_act = unbatchify(
                    action, env.agents, config["NUM_ENVS"], env.num_agents
                )
                env_act = {k: v.squeeze() for k, v in env_act.items()}

                # VALUE
                # output of wrapper is (num_envs, num_agents, world_state_size)
                # swap axes to (num_agents, num_envs, world_state_size) before reshaping to (num_actors, world_state_size)
                world_state = last_obs["world_state"].swapaxes(0,1)  
                world_state = ws_norm(world_state.reshape((config["NUM_ACTORS"],-1)))
                if LOCAL_CRITIC:
                    world_state = local_critic_in(obs_batch)
                
                cr_in = (
                    world_state[None, :],
                    last_done[np.newaxis, :],
                )
                qval, attn = None, None
                if PRD:
                    cr_hstate, value, bval, qval, attn = critic_network.apply(train_states[1].params, hstates[1], cr_in + (action, obs_batch[None]))
                    qval, attn = qval.squeeze(0), attn.squeeze(0)
                elif CREDIT == "gpae":
                    cr_hstate, value = critic_network.apply(train_states[1].params, hstates[1], cr_in + (action, pi.probs))
                    bval = value
                elif COMA:  # qval = Q(s, a) at the taken joint action; bval = counterfactual baseline under the behaviour policy
                    cr_hstate, value, qvec = critic_network.apply(train_states[1].params, hstates[1], cr_in + (action,))
                    qvec = qvec.squeeze(0)                                                    # (NUM_ACTORS, A)
                    qval = jnp.take_along_axis(qvec, action.squeeze(0)[:, None], -1)[:, 0]
                    bval = (pi.probs.squeeze(0) * qvec).sum(-1)
                elif CREDIT != "none":
                    cr_hstate, value, bval = critic_network.apply(train_states[1].params, hstates[1], cr_in + (action,))
                else:
                    cr_hstate, value = critic_network.apply(train_states[1].params, hstates[1], cr_in)
                    bval = value

                # STEP ENV
                rng, _rng = jax.random.split(rng)
                rng_step = jax.random.split(_rng, config["NUM_ENVS"])
                s0 = env_state.env_state.state  # SMAX state before the step (for ORACLE_REWARD)
                obsv, env_state, reward, done, info = jax.vmap(
                    env.step, in_axes=(0, 0, 0)
                )(rng_step, env_state, env_act)
                reward_batch = batchify(reward, env.agents, config["NUM_ACTORS"]).squeeze()
                if config.get("ORACLE_REWARD", False) or LRD or PRD or COMA:
                    # oracle per-agent credit: each enemy's normalized health loss is split among the allies that chose
                    # to attack it this step, by attack power; the rest of the team reward (win bonus) stays shared.
                    # shortcut: approximate split (cooldown/overkill ignored) and terminal steps (auto-reset state)
                    # fall back to the team reward; exact damage would need a patched SMAX _world_step.
                    s1 = env_state.env_state.state
                    nA, nEn, E_ = env.num_allies, env.num_enemies, config["NUM_ENVS"]
                    dmg = (s0.unit_health - s1.unit_health)[:, nA:] / env.unit_type_health[s0.unit_types[:, nA:]]
                    tgt = action.reshape(nA, E_).T - env.num_movement_actions             # (E, nA) enemy idx if attacking
                    att = (tgt[..., None] == jnp.arange(nEn)) & s0.unit_alive[:, :nA, None]
                    w = att * env.unit_type_attacks[s0.unit_types[:, :nA]][..., None]
                    if config.get("ORACLE_REFINED", False):  # only allies that could hit: in range, weapon ready this step
                        dist = jnp.linalg.norm(s0.unit_positions[:, :nA, None] - s0.unit_positions[:, None, nA:], axis=-1)
                        ok = (dist < env.unit_type_attack_ranges[s0.unit_types[:, :nA]][..., None]) & \
                             (s0.unit_weapon_cooldowns[:, :nA] <= (env.world_steps_per_env_step - 1) * env.time_per_step)[..., None]
                        w = jnp.where((w * ok).sum(1, keepdims=True) > 0, w * ok, w)
                    d = (w / jnp.maximum(w.sum(1, keepdims=True), 1e-8) * dmg[:, None, :]).sum(-1) / nEn   # (E, nA)
                    if config.get("ORACLE_SHUFFLE", False):  # control: same reward spread, wrong attribution (another agent's damage)
                        rng, _rs = jax.random.split(rng)
                        d = jnp.roll(d, jax.random.randint(_rs, (), 1, nA), axis=1)
                if config.get("ORACLE_REWARD", False):
                    r_team = reward[env.agents[0]]
                    r_i = jnp.where(done["__all__"][:, None], r_team[:, None], nA * d + (r_team - d.sum(1))[:, None])
                    reward_batch = r_i.T.reshape(-1)  # agent-major, mean over agents == team reward
                info = jax.tree.map(lambda x: x.reshape((config["NUM_ACTORS"])), info)
                if LRD or PRD or COMA:  # oracle split kept only to measure how well the learned split matches it
                    info = {**info, "oracle_d": d.T.reshape(-1)}
                done_batch = batchify(done, env.agents, config["NUM_ACTORS"]).squeeze()
                transition = Transition(
                    jnp.tile(done["__all__"], env.num_agents),
                    last_done,
                    action.squeeze(),
                    value.squeeze(),
                    reward_batch,
                    log_prob.squeeze(),
                    obs_batch,
                    world_state,
                    info,
                    avail_actions,
                    bval.squeeze(),
                    qval,
                    attn,
                    pi.probs.squeeze(0) if (CREDIT == "gpae" or config.get("RM_ACTCENTER") or config.get("RM_STATEONLY") or config.get("RM_PBSTATE")) else None,
                )
                runner_state = (train_states, env_state, obsv, done_batch, (ac_hstate, cr_hstate), rng)
                return runner_state, transition

            initial_hstates = runner_state[-2]
            runner_state, traj_batch = jax.lax.scan(
                _env_step, runner_state, None, config["NUM_STEPS"]
            )
            
            # CALCULATE ADVANTAGE
            train_states, env_state, last_obs, last_done, hstates, rng = runner_state
            if VALUE_NORM:  # running statistics ride at the end of train_states; rollout values are in normalised units
                vn_state, train_states = train_states[-1], train_states[:-1]
                vn_mu, vn_sd = vn_stats(vn_state)
                v_norm_old = traj_batch.value
                traj_batch = traj_batch._replace(value=v_norm_old * vn_sd + vn_mu)
            if LRD:
                rm_state, train_states = train_states[2], train_states[:2]
                nA, E_ = env.num_agents, config["NUM_ENVS"]
                nt = 1.0 - traj_batch.global_done.reshape(-1, nA, E_)[:, 0].astype(jnp.float32)  # non-terminal (T, E)
                r_team = traj_batch.reward.reshape(-1, nA, E_)[:, 0]                              # team reward (T, E)
                n_nt = jnp.maximum(nt.sum(), 1.0)
                sst = (jnp.square(r_team - (r_team * nt).sum() / n_nt) * nt).sum() / n_nt
                if DR:  # D_i = r - E_{c~pi_i} R(s, <c, a^-i>), with R fitted to the team reward from (global state, joint action)
                    s_g = traj_batch.world_state.reshape(-1, nA, E_, traj_batch.world_state.shape[-1])[:, 0]  # (T, E, D)
                    a_j = traj_batch.action.reshape(-1, nA, E_).swapaxes(1, 2)                                # (T, E, nA)
                    rm_loss = lambda p: (jnp.square(reward_net.apply(p, s_g, a_j) - r_team) * nt).sum() / n_nt
                    r2 = 1.0 - rm_loss(rm_state.params) / jnp.maximum(sst, 1e-8)
                    beta = jnp.clip(r2, 0.0, 1.0) if config.get("RM_GATE", False) else jnp.float32(1.0)  # ablation: LRD's gate
                    _, pi_all = actor_network.apply(train_states[0].params, initial_hstates[0],
                                                    (traj_batch.obs, traj_batch.done, traj_batch.avail_actions))
                    probs = pi_all.probs.reshape(-1, nA, E_, config["N_ACTIONS"]).swapaxes(1, 2)          # (T, E, nA, A)
                    r_cf = jax.lax.map(lambda z: reward_net.apply(rm_state.params, *z, method=JointRewardNet.counterfactual),
                                       (s_g, a_j))                                                        # per step: low memory
                    dh = (r_team[..., None] - (probs * r_cf).sum(-1)).swapaxes(1, 2)                      # (T, nA, E)
                    r_i = r_team[:, None] + beta * (dh - r_team[:, None])  # beta = 1: published D_i
                elif LIDR:  # r_i = r + D_i, D_i = R(s,o_i,a_i) - max_a R(s,o_i,a) (MLP here; the paper uses attention)
                    x = jnp.concatenate([traj_batch.world_state, traj_batch.obs], -1)                     # (T, NA, D)
                    taken = lambda q: jnp.take_along_axis(q, traj_batch.action[..., None], -1)[..., 0].reshape(-1, nA, E_)
                    rm_loss = lambda p: (jnp.square(taken(reward_net.apply(p, x)) - r_team[:, None]) * nt[:, None]).sum() / (n_nt * nA)
                    r2 = 1.0 - rm_loss(rm_state.params) / jnp.maximum(sst, 1e-8)
                    beta = jnp.clip(r2, 0.0, 1.0) if config.get("RM_GATE", False) else jnp.float32(1.0)  # ablation: LRD's gate
                    q = reward_net.apply(rm_state.params, x)                                              # (T, NA, A)
                    qmax = jnp.where(traj_batch.avail_actions > 0, q, -jnp.inf).max(-1).reshape(-1, nA, E_)
                    dh = taken(q) - qmax                                                                  # <= 0
                    r_i = r_team[:, None] + beta * dh  # beta = 1: published r + D_i
                elif SHAP:
                    F_o = traj_batch.obs.shape[-1]
                    o_s = traj_batch.obs.reshape(-1, nA, E_, F_o).transpose(2, 1, 0, 3)                     # (E, nA, T, F)
                    a_s = traj_batch.action.reshape(-1, nA, E_).transpose(2, 1, 0).astype(jnp.int32)    # (E, nA, T)
                    pos_s, tm_s = episode_pos_mask(traj_batch.global_done.reshape(-1, nA, E_)[:, 0], config["NUM_STEPS"])
                    K_ = config.get("RM_MICRO", 1)  # environment chunks (memory only)
                    ck = lambda z: z.reshape((K_, z.shape[0] // K_) + z.shape[1:])
                    zs_ = (ck(o_s), ck(a_s), ck(pos_s), ck(tm_s))
                    rng, _rs = jax.random.split(rng)
                    stas_eval = lambda prm, k: jax.lax.map(lambda z: reward_net.apply(prm, *z[:4], train=False, rngs={"coalition": z[4]}),
                                                           zs_ + (jax.random.split(k, K_),)).reshape(E_, nA, -1)
                    dh = stas_eval(rm_state.params, _rs).transpose(2, 1, 0)                               # (T, nA, E)
                    rm_loss = lambda p: (jnp.square(stas_eval(p, _rs).transpose(2, 1, 0).sum(1) - r_team) * nt).sum() / n_nt
                    r2 = 1.0 - (jnp.square(dh.sum(1) - r_team) * nt).sum() / n_nt / jnp.maximum(sst, 1e-8)
                    beta = jnp.float32(1.0)
                    r_i = dh
                else:
                    x = jnp.concatenate([traj_batch.obs, jax.nn.one_hot(traj_batch.action, config["N_ACTIONS"])], -1)
                    nMv = env.num_movement_actions
                    act3 = traj_batch.action.reshape(-1, nA, E_)
                    if config.get("RM_SHARE", False):  # how many alive allies chose the same attack target (SMAX-specific)
                        alive3 = traj_batch.avail_actions[..., :nMv - 1].any(-1).reshape(-1, nA, E_)  # moves only when alive
                        att3 = (act3 >= nMv) & alive3
                        # per-target counts read back by each attacker; the pairwise (nA x nA) compare crashed XLA at 30u
                        oh = jax.nn.one_hot(act3 - nMv, env.num_enemies) * att3[..., None]          # (T, nA, E, nEn)
                        same = jnp.take_along_axis(oh.sum(1, keepdims=True), jnp.clip(act3 - nMv, 0)[..., None], -1)[..., 0] * att3
                        sf = jnp.stack([att3, same / nA, att3 / jnp.maximum(same, 1)], -1).astype(jnp.float32)
                        x = jnp.concatenate([x, sf.reshape(-1, nA * E_, 3)], -1)
                    null = (act3 == nMv - 1) if config.get("RM_NULL", False) else jnp.zeros_like(act3, bool)  # stop -> 0
                    rs = jnp.sqrt(jnp.maximum(sst, 1e-12)) if config.get("RM_TNORM", False) else 1.0  # target normalization
                    rm_pred = lambda p: jnp.where(null, 0.0, reward_net.apply(p, x).reshape(-1, nA, E_) * rs)  # d_hat (T, nA, E)
                    rm_team = lambda p: rm_pred(p).sum(1)
                    rm_loss = lambda p: (jnp.square(rm_pred(p).sum(1) - r_team) * nt).sum() / n_nt
                    # rewards come from the model fitted on previous batches; trust the split only as far as it explains the team reward
                    r2 = 1.0 - rm_loss(rm_state.params) / jnp.maximum(sst, 1e-8)
                    beta = jnp.clip(r2, 0.0, 1.0) if config.get("RM_BETA") is None else jnp.float32(config["RM_BETA"])  # ablation: fixed beta
                    if config.get("RM_HEADROOM") is not None:
                        ep_h = traj_batch.info["returned_episode"].astype(jnp.float32)
                        won_h = traj_batch.info["returned_won_episode"].astype(jnp.float32)
                        w_h = (won_h * ep_h).sum() / jnp.maximum(ep_h.sum(), 1.0)
                        beta = beta * jnp.clip((1.0 - w_h) / config["RM_HEADROOM"], 0.0, 1.0)
                    if config.get("RM_TFRAC") is not None:  # second factor of beta (paper Eq. 5), key absent by default: 1 until fraction U0 of
                        # the updates, then linear in the fraction done before this update (2/U at the last update, 0 at the end of training)
                        u_frac = jnp.asarray(update_steps, jnp.float32) / config["NUM_UPDATES"]
                        beta = beta * jnp.clip((1.0 - u_frac) / (1.0 - config["RM_TFRAC"]), 0.0, 1.0)
                    if config.get("RM_SWITCH") is not None:
                        beta = beta * (jnp.asarray(update_steps, jnp.float32) / config["NUM_UPDATES"] < config["RM_SWITCH"])
                    dh = rm_pred(rm_state.params)
                    if config.get("RM_ACTCENTER", False) or config.get("RM_STATEONLY", False):
                        nAct_ = config["N_ACTIONS"]
                        pi_c = traj_batch.aprobs.reshape(-1, nA, E_, nAct_)
                        d_k = lambda k: reward_net.apply(rm_state.params, jnp.concatenate(
                            [traj_batch.obs, jax.nn.one_hot(jnp.full_like(traj_batch.action, k), nAct_)], -1)).reshape(-1, nA, E_) * rs
                        dbar_c = jax.lax.fori_loop(0, nAct_, lambda k, acc: acc + pi_c[..., k] * d_k(k), jnp.zeros_like(dh))
                        dh = dbar_c if config.get("RM_STATEONLY", False) else dh - dbar_c
                    if config.get("RM_PBSTATE", False):  # state part as potential-based shaping: own-action part + gamma (1 - done) Phi(o') - Phi(o), Phi(o) = sum_a pi(a|o) d(o, a)
                        nAct_ = config["N_ACTIONS"]
                        pi_c = traj_batch.aprobs.reshape(-1, nA, E_, nAct_)
                        d_k = lambda k: reward_net.apply(rm_state.params, jnp.concatenate(
                            [traj_batch.obs, jax.nn.one_hot(jnp.full_like(traj_batch.action, k), nAct_)], -1)).reshape(-1, nA, E_) * rs
                        phi_t = jax.lax.fori_loop(0, nAct_, lambda k, acc: acc + pi_c[..., k] * d_k(k), jnp.zeros_like(dh))
                        avail_T = batchify(jax.vmap(env.get_avail_actions)(env_state.env_state), env.agents, config["NUM_ACTORS"])
                        obs_T = obs_norm(batchify(last_obs, env.agents, config["NUM_ACTORS"]))
                        _, pi_T = actor_network.apply(train_states[0].params, hstates[0], (obs_T[None], last_done[None], avail_T))
                        p_T = pi_T.probs.reshape(nA, E_, nAct_)
                        dT_k = lambda k: reward_net.apply(rm_state.params, jnp.concatenate(
                            [obs_T, jax.nn.one_hot(jnp.full((obs_T.shape[0],), k), nAct_)], -1)).reshape(nA, E_) * rs
                        phi_T = jax.lax.fori_loop(0, nAct_, lambda k, acc: acc + p_T[..., k] * dT_k(k), jnp.zeros((nA, E_)))
                        phi_next = jnp.concatenate([phi_t[1:], phi_T[None]], 0)
                        # no potential after the episode ends (global_done, as in GAE) or after the agent dies (its done at t + 1)
                        dn_next = jnp.concatenate([traj_batch.done[1:], last_done[None]], 0).reshape(-1, nA, E_)
                        cont = (1.0 - traj_batch.global_done.reshape(-1, nA, E_)) * (1.0 - dn_next)
                        dh = (dh - phi_t) + config["GAMMA"] * cont * phi_next - phi_t
                    r_i = r_team[:, None] + beta * (nA * dh - dh.sum(1, keepdims=True))   # mean over agents == team reward
                    if config.get("RM_REPLACE", False):
                        r_i = (1.0 - beta) * r_team[:, None] + beta * nA * dh
                    if config.get("RM_KEEPTEAM", False):
                        r_i = r_team[:, None] + beta * (nA - 1) * dh
                r_i = jnp.where(nt[:, None] > 0, r_i, r_team[:, None])
                traj_batch = traj_batch._replace(reward=r_i.reshape(traj_batch.reward.shape))
                od = traj_batch.info["oracle_d"].reshape(-1, nA, E_)
                am = (traj_batch.obs[..., -6:].sum(-1) > 0).reshape(-1, nA, E_) * nt[:, None]
                mu = lambda z: (z * am).sum() / jnp.maximum(am.sum(), 1.0)
                cov = mu((dh - mu(dh)) * (od - mu(od)))
                rm_diag = dict(diag_rm_r2=r2, diag_rm_beta=beta,
                               diag_rm_corr=cov / jnp.sqrt(mu(jnp.square(dh - mu(dh))) * mu(jnp.square(od - mu(od))) + 1e-12))
                if SHAP:  # within-step correlation (who gets more than the step's mean) and sum_i phi_i vs the team reward
                    cw_ = lambda z: (z - (z * am).sum(1, keepdims=True) / jnp.maximum(am.sum(1, keepdims=True), 1.0)) * am
                    sw_, ow_ = cw_(dh), cw_(od)
                    ps_ = dh.sum(1)
                    rm_diag.update(diag_rm_corr_within=(sw_ * ow_).sum() / jnp.sqrt((sw_ * sw_).sum() * (ow_ * ow_).sum() + 1e-12),
                                   diag_shap_sum_corr=(((ps_ - (ps_ * nt).sum() / n_nt) * (r_team - (r_team * nt).sum() / n_nt) * nt).sum()
                                                       / jnp.sqrt(((jnp.square(ps_ - (ps_ * nt).sum() / n_nt)) * nt).sum() * sst * n_nt + 1e-12)))

                # RM_NORM: optimize the MSE divided by the batch reward variance (same option as runs/mpe/mappo_mpe.py;
                # tiny rewards otherwise leave Adam's updates at its epsilon). R^2 above is unchanged.
                rm_obj = (lambda p: rm_loss(p) / jnp.maximum(sst, 1e-12)) if (config.get("RM_NORM", False) or config.get("RM_TNORM", False)) else rm_loss

                if config.get("RM_ES", False) and (not (DR or LIDR or SHAP)):  # early stopping: fit on 80% of envs, keep the step with the
                    vm = (jnp.arange(E_) % 5 == 0).astype(jnp.float32)[None, :]  # lowest loss on the held-out 20%
                    lm = lambda p, m: (jnp.square(rm_team(p) - r_team) * m).sum() / jnp.maximum(m.sum(), 1.0)
                    scale = jnp.maximum(sst, 1e-12) if (config.get("RM_NORM", False) or config.get("RM_TNORM", False)) else 1.0

                    def rm_step(c, _):
                        st, best, bv = c
                        st = st.apply_gradients(grads=jax.grad(lambda p: lm(p, nt * (1 - vm)) / scale)(st.params))
                        v = lm(st.params, nt * vm)
                        best = jax.tree.map(lambda a, b: jnp.where(v < bv, a, b), st, best)
                        return (st, best, jnp.minimum(v, bv)), None
                    (_, rm_state, _), _ = jax.lax.scan(rm_step, (rm_state, rm_state, lm(rm_state.params, nt * vm)), None,
                                                       config.get("RM_STEPS", 32))
                elif SHAP:  # official STAS fit: train mode (dropout), fresh coalitions and a random minibatch of environments every step
                    # (official: minibatches of 256 trajectories of 25 steps = 6,400 steps; here RM_STAS_MB envs x NUM_STEPS steps)
                    scale = jnp.maximum(sst, 1e-12) if (config.get("RM_NORM", False) or config.get("RM_TNORM", False)) else 1.0
                    MB_ = min(config.get("RM_STAS_MB", 32), E_)
                    zt_ = (o_s, a_s, pos_s, tm_s, r_team.T, nt.T)

                    def rm_step(c, _):
                        st, key = c
                        key, kp, k1, k2 = jax.random.split(key, 4)
                        z = jax.tree.map(lambda v: v[jax.random.permutation(kp, E_)[:MB_]], zt_)
                        lf = lambda p: (jnp.square(reward_net.apply(p, *z[:4], train=True, rngs={"coalition": k1, "dropout": k2}).sum(1)
                                                   - z[4]) * z[5]).sum() / jnp.maximum(z[5].sum(), 1.0) / scale
                        l, g = jax.value_and_grad(lf)(st.params)
                        return (st.apply_gradients(grads=g), key), l
                    rng, _rf = jax.random.split(rng)
                    (rm_state, _), _ = jax.lax.scan(rm_step, (rm_state, _rf), None, config.get("RM_STEPS", 32))
                else:
                    def rm_step(st, _):
                        l, g = jax.value_and_grad(rm_obj)(st.params)
                        return st.apply_gradients(grads=g), l
                    rm_state, _ = jax.lax.scan(rm_step, rm_state, None, config.get("RM_STEPS", 32))

            if PRD:
                # PRD-MAPPO-shared relabel from Q's attention at rollout time. Sec. 3.3: the shared reward is split in
                # proportion to the mean attention the other agents pay to j. Sec. 4 calls the shared variant the soft one,
                # so (Sec. 3.2, soft relevance) agent i's reward is its share plus sum_{j != i} w_ji share_j (w_ii = 1).
                nA, E_ = env.num_agents, config["NUM_ENVS"]
                r_cols = traj_batch.reward                                            # team reward in every column (T, NA)
                r_team = r_cols.reshape(-1, nA, E_)[:, 0]                              # (T, E)
                W4 = traj_batch.attn.reshape(-1, nA, E_, nA)                           # W4[t, i, e, j] = w_ij (i attends to j)
                if config.get("PRD_MASK_DEAD", False):  # only alive agents attend, and only alive agents get a share
                    alive_ = (traj_batch.obs[..., -6:].sum(-1) > 0).reshape(-1, nA, E_).astype(jnp.float32)  # (T, N, E)
                    W4 = W4 * alive_[..., None] * alive_.transpose(0, 2, 1)[:, None] * (1.0 - jnp.eye(nA))[None, :, None, :]
                Wt = W4.sum(1) / (nA - 1)                                              # (T, E, N): mean attention paid to j
                frac = Wt / jnp.maximum(Wt.sum(-1, keepdims=True), 1e-8)
                share = r_team[..., None] * frac                                       # sums to the team reward
                coef = frac + jnp.einsum("tjei,tej->tei", W4, frac)  # agent i's weight: own share + sum_{j != i} w_ji share_j
                if config.get("PRD_SCALE", False):
                    # unscaled weights sum to about 2, so each agent got about 2/N of the team reward; the authors' code multiplies by N)
                    coef = coef * nA / jnp.maximum(coef.sum(-1, keepdims=True), 1e-8)
                if config.get("PRD_SPLIT", "reward") == "return":  # Sec. 3.3 literally: split the shared (lambda-)return at s_t,
                    coef_cols = coef.transpose(0, 2, 1).reshape(r_cols.shape)  # applied after the team return is computed (below)
                else:  # split each step's team reward with that step's weights, then per-agent GAE
                    traj_batch = traj_batch._replace(reward=(r_team[..., None] * coef).transpose(0, 2, 1).reshape(r_cols.shape))
                # diagnostics: agreement of the split with the oracle damage split; attention entropy (1 = uniform)
                nt = 1.0 - traj_batch.global_done.reshape(-1, nA, E_)[:, 0].astype(jnp.float32)
                od = traj_batch.info["oracle_d"].reshape(-1, nA, E_).transpose(0, 2, 1)  # (T, E, N)
                am = (traj_batch.obs[..., -6:].sum(-1) > 0).reshape(-1, nA, E_).transpose(0, 2, 1) * nt[..., None]
                mu = lambda z: (z * am).sum() / jnp.maximum(am.sum(), 1.0)
                cov = mu((share - mu(share)) * (od - mu(od)))
                cw = lambda z: (z - (z * am).sum(-1, keepdims=True) / jnp.maximum(am.sum(-1, keepdims=True), 1.0)) * am
                sw, ow = cw(share), cw(od)  # within-step: who gets more than the step's mean (the part that is credit)
                prd_diag = dict(
                    diag_prd_corr_within=(sw * ow).sum() / jnp.sqrt((sw * sw).sum() * (ow * ow).sum() + 1e-12),
                    diag_prd_corr=cov / jnp.sqrt(mu(jnp.square(share - mu(share))) * mu(jnp.square(od - mu(od))) + 1e-12),
                    diag_prd_attn_ent=-(W4 * jnp.log(jnp.maximum(W4, 1e-12))).sum(-1).mean() / jnp.log(nA - 1.0),
                    diag_prd_frac_max=frac.max(-1).mean())

            last_world_state = last_obs["world_state"].swapaxes(0,1)
            last_world_state = ws_norm(last_world_state.reshape((config["NUM_ACTORS"],-1)))
            if LOCAL_CRITIC:
                last_world_state = local_critic_in(obs_norm(batchify(last_obs, env.agents, config["NUM_ACTORS"])))

            cr_in = (
                last_world_state[None, :],
                last_done[np.newaxis, :],
            )
            if PRD:  # Q's lambda-return needs a joint action at s_T for its bootstrap: sample it from the current actor
                avail_T = batchify(jax.vmap(env.get_avail_actions)(env_state.env_state), env.agents, config["NUM_ACTORS"])
                obs_T = obs_norm(batchify(last_obs, env.agents, config["NUM_ACTORS"]))
                _, pi_T = actor_network.apply(train_states[0].params, hstates[0], (obs_T[None], last_done[None], avail_T))
                rng, _rq = jax.random.split(rng)
                _, last_val, _, q_T, _ = critic_network.apply(train_states[1].params, hstates[1], cr_in + (pi_T.sample(seed=_rq), obs_T[None]))
                q_T = q_T.squeeze()
            elif CREDIT == "gpae":
                avail_T = batchify(jax.vmap(env.get_avail_actions)(env_state.env_state), env.agents, config["NUM_ACTORS"])
                obs_T = obs_norm(batchify(last_obs, env.agents, config["NUM_ACTORS"]))
                _, pi_T = actor_network.apply(train_states[0].params, hstates[0], (obs_T[None], last_done[None], avail_T))
                rng, _rq = jax.random.split(rng)
                _, last_val = critic_network.apply(train_states[1].params, hstates[1], cr_in + (pi_T.sample(seed=_rq), pi_T.probs))
            elif COMA:  # Q's SARSA(lambda) bootstrap needs a joint action at s_T: sample it from the current actor (as PRD)
                avail_T = batchify(jax.vmap(env.get_avail_actions)(env_state.env_state), env.agents, config["NUM_ACTORS"])
                obs_T = obs_norm(batchify(last_obs, env.agents, config["NUM_ACTORS"]))
                _, pi_T = actor_network.apply(train_states[0].params, hstates[0], (obs_T[None], last_done[None], avail_T))
                rng, _rq = jax.random.split(rng)
                a_T = pi_T.sample(seed=_rq)
                _, last_val, qvec_T = critic_network.apply(train_states[1].params, hstates[1], cr_in + (a_T,))
                q_T = jnp.take_along_axis(qvec_T.squeeze(0), a_T.squeeze(0)[:, None], -1)[:, 0]
            else:
                _, last_val = critic_network.apply(train_states[1].params, hstates[1], cr_in)
            last_val = last_val.squeeze()
            if VALUE_NORM:
                last_val = last_val * vn_sd + vn_mu

            def _calculate_gae(traj_batch, last_val):
                def _get_advantages(gae_and_next_value, transition):
                    gae, next_value = gae_and_next_value
                    done, value, reward = (
                        transition.global_done,
                        transition.value,
                        transition.reward,
                    )
                    delta = reward + config["GAMMA"] * next_value * (1 - done) - value
                    gae = (
                        delta
                        + config["GAMMA"] * config["GAE_LAMBDA"] * (1 - done) * gae
                    )
                    return (gae, value), gae

                _, advantages = jax.lax.scan(
                    _get_advantages,
                    (jnp.zeros_like(last_val), last_val),
                    traj_batch,
                    reverse=True,
                    unroll=16,
                )
                return advantages, advantages + traj_batch.value

            advantages, targets = _calculate_gae(traj_batch, last_val)
            tgt_v = targets
            if CREDIT == "td":  # per-agent GAE with b_i(s, a^{-i}) as the value at every step; bootstrap with V(s_T)
                adv_b, tgt_b = _calculate_gae(traj_batch._replace(value=traj_batch.bvalue), last_val)
                advantages, targets = adv_b, jnp.stack([tgt_v, tgt_b], -1)
                if PRD:  # Q_i regresses on the team lambda-return, bootstrapped with itself (SARSA(lambda))
                    _, tgt_q = _calculate_gae(traj_batch._replace(value=traj_batch.qvalue, reward=r_cols), q_T)
                    targets = jnp.concatenate([targets, tgt_q[..., None]], -1)
                    prd_diag["diag_prd_q_ev"] = 1.0 - jnp.var(tgt_q - traj_batch.qvalue) / jnp.maximum(jnp.var(tgt_q), 1e-8)
                    if config.get("PRD_SPLIT", "reward") == "return":  # per-agent return = weight(s_t) x team lambda-return (Q's target)
                        y_ = coef_cols * tgt_q
                        advantages, targets = y_ - traj_batch.bvalue, jnp.stack([y_, y_, tgt_q], -1)
            elif CREDIT == "step":  # swap the baseline at step t only: lambda-return - b_i
                advantages = advantages + traj_batch.value - traj_batch.bvalue
                targets = jnp.stack([tgt_v, tgt_v], -1)
            elif COMA:  # single-step counterfactual advantage (no GAE); Q regresses on the team SARSA(lambda) return
                _, tgt_q = _calculate_gae(traj_batch._replace(value=traj_batch.qvalue), q_T)
                adv_team = advantages                                                  # team GAE on V (diagnostic only)
                advantages, targets = traj_batch.qvalue - traj_batch.bvalue, jnp.stack([tgt_v, tgt_q], -1)
                nA, E_ = env.num_agents, config["NUM_ENVS"]
                al_ = (traj_batch.obs[..., -6:].sum(-1) > 0).astype(jnp.float32)  # alive (T, NA)
                nt_ = 1.0 - traj_batch.global_done.astype(jnp.float32)
                msd = lambda z, m: jnp.sqrt((jnp.square(z - (z * m).sum() / jnp.maximum(m.sum(), 1.0)) * m).sum() / jnp.maximum(m.sum(), 1.0))
                a3 = advantages.reshape(-1, nA, E_)
                od = traj_batch.info["oracle_d"].reshape(-1, nA, E_)
                am = (al_ * nt_).reshape(-1, nA, E_)
                mu = lambda z: (z * am).sum() / jnp.maximum(am.sum(), 1.0)
                cw = lambda z: (z - (z * am).sum(1, keepdims=True) / jnp.maximum(am.sum(1, keepdims=True), 1.0)) * am
                sw, ow = cw(a3), cw(od)
                coma_diag = dict(
                    diag_coma_q_ev=1.0 - jnp.var(tgt_q - traj_batch.qvalue) / jnp.maximum(jnp.var(tgt_q), 1e-8),
                    diag_coma_adv_sd=msd(advantages, al_), diag_coma_teamgae_sd=msd(adv_team, al_),
                    # correlation of the counterfactual advantage with the damage split (Fig. 5 uses the reward term instead)
                    diag_coma_corr=mu((a3 - mu(a3)) * (od - mu(od))) / jnp.sqrt(mu(jnp.square(a3 - mu(a3))) * mu(jnp.square(od - mu(od))) + 1e-12),
                    diag_coma_corr_within=(sw * ow).sum() / jnp.sqrt((sw * sw).sum() * (ow * ow).sum() + 1e-12))

            # UPDATE NETWORK
            def _update_epoch(update_state, unused):
                def _update_minbatch(train_states, batch_info):
                    batch_info, (mb_idx, colmask) = batch_info  # colmask: (MB_cols,) env-subset mask per column
                    actor_train_state, critic_train_state = train_states
                    old_actor_params = actor_train_state.params
                    ac_init_hstate, cr_init_hstate, traj_batch, advantages, targets = batch_info

                    def _actor_loss_fn(actor_params, init_hstate, traj_batch, gae):
                        # RERUN NETWORK
                        _, pi = actor_network.apply(
                            actor_params,
                            init_hstate.squeeze(),
                            (traj_batch.obs, traj_batch.done, traj_batch.avail_actions),
                        )
                        log_prob = pi.log_prob(traj_batch.action)

                        # CALCULATE ACTOR LOSS
                        logratio = log_prob - traj_batch.log_prob
                        ratio = jnp.exp(logratio)
                        if config.get("FIX_DEAD", False):
                            am = (traj_batch.obs[..., -6:].sum(-1) > 0).astype(jnp.float32)
                        else:
                            am = jnp.ones_like(gae)
                        if config.get("ACTOR_ENV_FRAC", 1.0) < 1.0:
                            am = am * colmask[0][None, :]
                        n_am = jnp.maximum(am.sum(), 1.0)
                        mavg = lambda x: (x * am).sum() / n_am
                        g_mu = mavg(gae)
                        gae = (gae - g_mu) / (jnp.sqrt(mavg(jnp.square(gae - g_mu))) + 1e-8)
                        loss_actor1 = ratio * gae
                        loss_actor2 = (
                            jnp.clip(
                                ratio,
                                1.0 - config["CLIP_EPS"],
                                1.0 + config["CLIP_EPS"],
                            )
                            * gae
                        )
                        loss_actor = -jnp.minimum(loss_actor1, loss_actor2)
                        loss_actor = mavg(loss_actor)
                        entropy = mavg(pi.entropy())
                        
                        # debug
                        approx_kl = mavg((ratio - 1) - logratio)
                        clip_frac = mavg((jnp.abs(ratio - 1) > config["CLIP_EPS"]).astype(jnp.float32))
                        
                        actor_loss = loss_actor - config["ENT_COEF"] * entropy
                        
                        return actor_loss, (loss_actor, entropy, ratio, approx_kl, clip_frac)
                    
                    def _critic_loss_fn(critic_params, init_hstate, traj_batch, targets):
                        if config.get("CRITIC_LOSS", "mse") == "hlgauss":
                            _, value, logits = critic_network.apply(
                                critic_params, init_hstate.squeeze(), (traj_batch.world_state, traj_batch.done),
                                return_logits=True)
                            tgt = hl_gauss_target(targets, config["HL_VMIN"], config["HL_VMAX"], config["HL_BINS"])
                            ce = -(jax.lax.stop_gradient(tgt) * jax.nn.log_softmax(logits)).sum(-1).mean()
                            value_loss = 0.5 * jnp.square(value - targets).mean()  # logged only
                            return config["VF_COEF"] * ce, (value_loss)
                        # RERUN NETWORK
                        cr_x = (traj_batch.world_state, traj_batch.done)
                        if PRD:
                            _, value, bpred, qpred, _ = critic_network.apply(critic_params, init_hstate.squeeze(), cr_x + (traj_batch.action, traj_batch.obs))
                            targets, targets_b, targets_q = targets[..., 0], targets[..., 1], targets[..., 2]
                        elif CREDIT == "gpae":
                            _, value = critic_network.apply(critic_params, init_hstate.squeeze(), cr_x + (traj_batch.action, traj_batch.aprobs))
                        elif COMA:
                            _, value, qvec_p = critic_network.apply(critic_params, init_hstate.squeeze(), cr_x + (traj_batch.action,))
                            qpred = jnp.take_along_axis(qvec_p, traj_batch.action[..., None], -1)[..., 0]
                            targets, targets_q = targets[..., 0], targets[..., 1]
                        elif CREDIT != "none":
                            _, value, bpred = critic_network.apply(critic_params, init_hstate.squeeze(), cr_x + (traj_batch.action,))
                            targets, targets_b = targets[..., 0], targets[..., 1]
                        else:
                            _, value = critic_network.apply(critic_params, init_hstate.squeeze(), cr_x)
                        cm = jnp.broadcast_to(colmask[1][None, :], value.shape)
                        cmean = lambda x: (x * cm).sum() / jnp.maximum(cm.sum(), 1.0)

                        # CALCULATE VALUE LOSS
                        def vloss(pred, old, tgt):
                            clipped = old + (pred - old).clip(-config["CLIP_EPS"], config["CLIP_EPS"])
                            l1, l2 = jnp.square(pred - tgt), jnp.square(clipped - tgt)
                            return 0.5 * cmean(l1) if config.get("NO_VCLIP", False) else 0.5 * cmean(jnp.maximum(l1, l2))
                        value_loss = vloss(value, traj_batch.value, targets)
                        if CREDIT in ("step", "td"):
                            value_loss = value_loss + vloss(bpred, traj_batch.bvalue, targets_b)
                        if PRD or COMA:
                            value_loss = value_loss + vloss(qpred, traj_batch.qvalue, targets_q)
                        critic_loss = config["VF_COEF"] * value_loss
                        return critic_loss, (value_loss)

                    MB_K = config.get("MICRO_BATCHES", 1)
                    if MB_K == 1:
                        actor_grad_fn = jax.value_and_grad(_actor_loss_fn, has_aux=True)
                        actor_loss, actor_grads = actor_grad_fn(
                            actor_train_state.params, ac_init_hstate, traj_batch, advantages
                        )
                        critic_grad_fn = jax.value_and_grad(_critic_loss_fn, has_aux=True)
                        critic_loss, critic_grads = critic_grad_fn(
                            critic_train_state.params, cr_init_hstate, traj_batch, targets
                        )
                    else:
                        # Same update with less memory: the minibatch's columns are split into MB_K contiguous chunks
                        # (columns are independent sequences) and the loss gradients are summed over chunks. Advantage
                        # normalisation and every mean use minibatch-level statistics, so the summed loss and gradient
                        # equal the unchunked ones (up to float summation order). Team critic (CREDIT none, mse) only;
                        # LRD is allowed: it only relabels rewards before GAE and its reward model is fitted outside this update.
                        assert CREDIT == "none" and config.get("CRITIC_LOSS", "mse") == "mse" and not PRD
                        if config.get("FIX_DEAD", False):
                            am_f = (traj_batch.obs[..., -6:].sum(-1) > 0).astype(jnp.float32)
                        else:
                            am_f = jnp.ones_like(advantages)
                        if config.get("ACTOR_ENV_FRAC", 1.0) < 1.0:
                            am_f = am_f * colmask[0][None, :]
                        n_am = jnp.maximum(am_f.sum(), 1.0)
                        g_mu = (advantages * am_f).sum() / n_am
                        g_sd = jnp.sqrt((jnp.square(advantages - g_mu) * am_f).sum() / n_am) + 1e-8
                        cm_f = jnp.broadcast_to(colmask[1][None, :], advantages.shape)
                        n_cm = jnp.maximum(cm_f.sum(), 1.0)

                        def split(x):  # (d0, cols, ...) -> (MB_K, d0, cols / MB_K, ...)
                            return jnp.moveaxis(x.reshape((x.shape[0], MB_K, x.shape[1] // MB_K) + x.shape[2:]), 1, 0)

                        def actor_chunk(params, h0, tb, gae, am):
                            _, pi = actor_network.apply(params, h0.squeeze(), (tb.obs, tb.done, tb.avail_actions))
                            logratio = pi.log_prob(tb.action) - tb.log_prob
                            ratio = jnp.exp(logratio)
                            g = (gae - g_mu) / g_sd
                            l = -jnp.minimum(ratio * g, jnp.clip(ratio, 1.0 - config["CLIP_EPS"], 1.0 + config["CLIP_EPS"]) * g)
                            msum = lambda x: (x * am).sum() / n_am
                            la, ent = msum(l), msum(pi.entropy())
                            aux = jnp.stack([la, ent, msum((ratio - 1) - logratio),
                                             msum((jnp.abs(ratio - 1) > config["CLIP_EPS"]).astype(jnp.float32))])
                            return la - config["ENT_COEF"] * ent, (aux, ratio)

                        def critic_chunk(params, h0, tb, tgt, cm):
                            _, value = critic_network.apply(params, h0.squeeze(), (tb.world_state, tb.done))
                            clipped = tb.value + (value - tb.value).clip(-config["CLIP_EPS"], config["CLIP_EPS"])
                            l1, l2 = jnp.square(value - tgt), jnp.square(clipped - tgt)
                            vl = 0.5 * ((l1 if config.get("NO_VCLIP", False) else jnp.maximum(l1, l2)) * cm).sum() / n_cm
                            return config["VF_COEF"] * vl, vl

                        def chunk_body(carry, x):
                            ga, gc, sa, sc = carry
                            h_a, h_c, tb, gae, tgt, am, cm = x
                            (la_, (aux, ratio_c)), g1 = jax.value_and_grad(actor_chunk, has_aux=True)(
                                actor_train_state.params, h_a, tb, gae, am)
                            (lc_, vl_), g2 = jax.value_and_grad(critic_chunk, has_aux=True)(
                                critic_train_state.params, h_c, tb, tgt, cm)
                            add = lambda a, b: jax.tree.map(jnp.add, a, b)
                            return (add(ga, g1), add(gc, g2), sa + jnp.concatenate([la_[None], aux]),
                                    sc + jnp.stack([lc_, vl_])), ratio_c

                        xs = (split(ac_init_hstate), split(cr_init_hstate), jax.tree.map(split, traj_batch),
                              split(advantages), split(targets), split(am_f), split(cm_f))
                        z = lambda t: jax.tree.map(jnp.zeros_like, t)
                        (actor_grads, critic_grads, sa, sc), ratio_k = jax.lax.scan(
                            chunk_body, (z(actor_train_state.params), z(critic_train_state.params), jnp.zeros(5), jnp.zeros(2)), xs)
                        ratio_full = jnp.moveaxis(ratio_k, 0, 1).reshape(advantages.shape)  # back to (T, cols)
                        actor_loss = (sa[0], (sa[1], sa[2], ratio_full, sa[3], sa[4]))
                        critic_loss = (sc[0], sc[1])
                    
                    conflict = {}
                    if config.get("MEASURE_CONFLICT"):
                        # per-unit-type policy gradients on two random halves of the actor columns
                        # (column position is a random split since minibatches are shuffled)
                        from jax.flatten_util import ravel_pytree
                        tbits = traj_batch.obs[..., -6:]                      # own unit-type one-hot
                        alive = tbits.sum(-1) > 0
                        tid = jnp.argmax(tbits, -1)
                        half = (jnp.arange(tid.shape[1]) % 2)[None, :]         # (1, actors)

                        def surrogate(params, w):
                            _, pi = actor_network.apply(params, ac_init_hstate.squeeze(),
                                                        (traj_batch.obs, traj_batch.done, traj_batch.avail_actions))
                            ratio = jnp.exp(pi.log_prob(traj_batch.action) - traj_batch.log_prob)
                            g = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
                            l = -jnp.minimum(ratio * g, jnp.clip(ratio, 1 - config["CLIP_EPS"], 1 + config["CLIP_EPS"]) * g)
                            return (l * w).sum() / jnp.maximum(w.sum(), 1.0)
                        G = {}
                        for t in config["TYPE_IDS"]:
                            for h in (0, 1):
                                w = (alive & (tid == t) & (half == h)).astype(jnp.float32)
                                G[(t, h)] = ravel_pytree(jax.grad(surrogate)(actor_train_state.params, w))[0]
                        cos = lambda a, b: (a @ b) / (jnp.linalg.norm(a) * jnp.linalg.norm(b) + 1e-12)
                        T = config["TYPE_IDS"]
                        for t in T:
                            conflict[f"cos_within_{t}"] = cos(G[(t, 0)], G[(t, 1)])
                            conflict[f"norm_{t}"] = jnp.linalg.norm(G[(t, 0)] + G[(t, 1)]) / 2
                        for i, t in enumerate(T):
                            for u in T[i + 1:]:
                                conflict[f"cos_cross_{t}_{u}"] = (cos(G[(t, 0)], G[(u, 1)]) + cos(G[(t, 1)], G[(u, 0)])) / 2
                    if config.get("GRAD_SNR"):
                        # cosine between actor gradients on two disjoint random halves of the minibatch columns
                        from jax.flatten_util import ravel_pytree
                        am_ = (traj_batch.obs[..., -6:].sum(-1) > 0)
                        half_ = (jnp.arange(am_.shape[1]) % 2)[None, :]

                        def half_grad(h):
                            w = (am_ & (half_ == h)).astype(jnp.float32)

                            def sur(params):
                                _, pi = actor_network.apply(params, ac_init_hstate.squeeze(),
                                                            (traj_batch.obs, traj_batch.done, traj_batch.avail_actions))
                                ratio = jnp.exp(pi.log_prob(traj_batch.action) - traj_batch.log_prob)
                                g = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
                                l = -jnp.minimum(ratio * g, jnp.clip(ratio, 1 - config["CLIP_EPS"], 1 + config["CLIP_EPS"]) * g)
                                return (l * w).sum() / jnp.maximum(w.sum(), 1.0)
                            return ravel_pytree(jax.grad(sur)(actor_train_state.params))[0]
                        g0, g1 = half_grad(0), half_grad(1)
                        conflict["diag_gcos"] = (g0 @ g1) / (jnp.linalg.norm(g0) * jnp.linalg.norm(g1) + 1e-12)
                        conflict["diag_gnorm"] = jnp.linalg.norm(g0 + g1) / 2
                        # alive samples per half: the minibatch grows with unit count, so raw gcos is not
                        # comparable across maps. per-sample SNR ~= gcos / ((1 - gcos) * diag_gn)
                        conflict["diag_gn"] = (am_ & (half_ == 0)).sum().astype(jnp.float32)
                    actor_train_state = actor_train_state.apply_gradients(grads=actor_grads)
                    if config.get("MEASURE_CHURN"):
                        # churn: policy change on states NOT in this minibatch (the epoch's last minibatch)
                        ref = jax.tree.map(lambda x: x[-1], minibatches)
                        r_h, _, r_tb, _, _ = ref
                        nmb = config["NUM_MINIBATCHES"]

                        def kl_on(h, tb):
                            _, p0 = actor_network.apply(old_actor_params, h.squeeze(), (tb.obs, tb.done, tb.avail_actions))
                            _, p1 = actor_network.apply(actor_train_state.params, h.squeeze(), (tb.obs, tb.done, tb.avail_actions))
                            alive = (tb.obs[..., -6:].sum(-1) > 0).astype(jnp.float32)
                            return (p0.kl_divergence(p1) * alive).sum() / jnp.maximum(alive.sum(), 1.0)
                        valid = (mb_idx != nmb - 1).astype(jnp.float32) * nmb / (nmb - 1)
                        conflict["churn_off"] = kl_on(r_h, r_tb) * valid
                        conflict["churn_on"] = kl_on(ac_init_hstate, traj_batch)
                    critic_train_state = critic_train_state.apply_gradients(grads=critic_grads)
                    
                    total_loss = actor_loss[0] + critic_loss[0]
                    loss_info = {
                        "total_loss": total_loss,
                        "actor_loss": actor_loss[0],
                        "value_loss": critic_loss[0],
                        "entropy": actor_loss[1][1],
                        "ratio": actor_loss[1][2],
                        "approx_kl": actor_loss[1][3],
                        "clip_frac": actor_loss[1][4],
                        **conflict,
                    }
                    
                    return (actor_train_state, critic_train_state), loss_info

                (
                    train_states,
                    init_hstates,
                    traj_batch,
                    advantages,
                    targets,
                    rng,
                ) = update_state
                rng, _rng = jax.random.split(rng)

                init_hstates = jax.tree.map(lambda x: jnp.reshape(
                    x, (1, config["NUM_ACTORS"], -1)
                ), init_hstates)
                
                batch = (
                    init_hstates[0],
                    init_hstates[1],
                    traj_batch,
                    advantages.squeeze(),
                    targets.squeeze(),
                )
                if config.get("ENV_SHUFFLE", False):
                    E_, M_ = config["NUM_ENVS"], config["NUM_MINIBATCHES"]
                    pe = jax.random.permutation(_rng, E_).reshape(M_, 1, E_ // M_)
                    permutation = (jnp.arange(config["N_AGENTS"])[None, :, None] * E_ + pe).reshape(-1)
                else:
                    permutation = jax.random.permutation(_rng, config["NUM_ACTORS"])

                shuffled_batch = jax.tree.map(
                    lambda x: jnp.take(x, permutation, axis=1), batch
                )

                minibatches = jax.tree.map(
                    lambda x: jnp.swapaxes(
                        jnp.reshape(
                            x,
                            [x.shape[0], config["NUM_MINIBATCHES"], -1]
                            + list(x.shape[2:]),
                        ),
                        1,
                        0,
                    ),
                    shuffled_batch,
                )

                #train_states = (actor_train_state, critic_train_state)
                env_of_col = jnp.arange(config["NUM_ACTORS"]) % config["NUM_ENVS"]
                col_masks = jnp.stack([
                    (env_of_col < config.get("ACTOR_ENV_FRAC", 1.0) * config["NUM_ENVS"]).astype(jnp.float32),
                    (env_of_col < config.get("CRITIC_ENV_FRAC", 1.0) * config["NUM_ENVS"]).astype(jnp.float32),
                ])
                col_masks = jnp.take(col_masks, permutation, axis=1).reshape(2, config["NUM_MINIBATCHES"], -1).swapaxes(0, 1)
                if config.get("MB_GATHER", False) and not config.get("MEASURE_CHURN"):
                    # same minibatches (minibatch m = columns permutation[m*C/M:(m+1)*C/M], in order), gathered inside the
                    # scan instead of from a shuffled copy of the whole batch: saves one batch-sized buffer (512 envs at
                    # 20 units: 13.4 GiB -> fits an 11 GB card). The shuffled copy above is then dead code for XLA.
                    def _gather_minbatch(train_states, xs):
                        idx, rest = xs
                        return _update_minbatch(train_states, (jax.tree.map(lambda x: jnp.take(x, idx, axis=1), batch), rest))
                    train_states, loss_info = jax.lax.scan(
                        _gather_minbatch, train_states,
                        (permutation.reshape(config["NUM_MINIBATCHES"], -1), (jnp.arange(config["NUM_MINIBATCHES"]), col_masks)))
                else:
                    train_states, loss_info = jax.lax.scan(
                        _update_minbatch, train_states, (minibatches, (jnp.arange(config["NUM_MINIBATCHES"]), col_masks))
                    )
                update_state = (
                    train_states,
                    jax.tree.map(lambda x: x.squeeze(), init_hstates),
                    traj_batch,
                    advantages,
                    targets,
                    rng,
                )
                return update_state, loss_info

            upd_traj, upd_targets = traj_batch, targets
            if VALUE_NORM:  # update the statistics with this batch's targets; the critic regresses on normalised targets
                vn_state = vn_update(vn_state, targets)
                vn_mu2, vn_sd2 = vn_stats(vn_state)
                upd_traj, upd_targets = traj_batch._replace(value=v_norm_old), (targets - vn_mu2) / vn_sd2
            update_state = (
                train_states,
                initial_hstates,
                upd_traj,
                advantages,
                upd_targets,
                rng,
            )
            update_state, loss_info = jax.lax.scan(
                _update_epoch, update_state, None, config["UPDATE_EPOCHS"]
            )
            loss_info["ratio_0"] = loss_info["ratio"].at[0,0].get()
            loss_info = jax.tree.map(lambda x: x.mean(), loss_info)
            
            train_states = update_state[0]
            H = config["FED_H"]
            if H > 0:
                do = (update_steps + 1) % H == 0

                def agg(ts):
                    return ts.replace(params=jax.tree.map(
                        lambda x: jnp.where(do, jax.lax.pmean(x, "client"), x), ts.params))
                train_states = (agg(train_states[0]),
                                agg(train_states[1]) if config["FED_CRITIC"] else train_states[1])
            metric = traj_batch.info
            metric = jax.tree.map(
                lambda x: x.reshape(
                    (config["NUM_STEPS"], config["NUM_ENVS"], env.num_agents)
                ),
                traj_batch.info,
            )
            metric["loss"] = loss_info
            if LRD:
                metric["loss"].update(rm_diag)
            if PRD:
                metric["loss"].update(prd_diag)
            if COMA:
                metric["loss"].update(coma_diag)
            rng = update_state[-1]

            def callback(metric):
                wandb.log(
                    {
                        # the metrics have an agent dimension, but this is identical
                        # for all agents so index into the 0th item of that dimension.
                        "returns": metric["returned_episode_returns"][:, :, 0][
                            metric["returned_episode"][:, :, 0]
                        ].mean(),
                        "win_rate": metric["returned_won_episode"][:, :, 0][
                            metric["returned_episode"][:, :, 0]
                        ].mean(),
                        "env_step": metric["update_steps"]
                        * config["NUM_ENVS"]
                        * config["NUM_STEPS"],
                        **metric["loss"],
                    }
                )
            
            if config.get("DIAG", False):
                targets_all, targets = targets, tgt_v
                alive = traj_batch.obs[..., -6:].sum(-1) > 0
                start = traj_batch.done & alive

                def ev(mask):
                    m = mask.astype(jnp.float32)
                    n = jnp.maximum(m.sum(), 1.0)
                    mu = (targets * m).sum() / n
                    var_t = (jnp.square(targets - mu) * m).sum() / n
                    err = targets - traj_batch.value
                    var_e = (jnp.square(err - (err * m).sum() / n) * m).sum() / n
                    return 1.0 - var_e / jnp.maximum(var_t, 1e-8)

                af = alive.astype(jnp.float32)
                if CREDIT in ("step", "td"):
                    tb_ = targets_all[..., 1]; m_ = af; n_ = jnp.maximum(m_.sum(), 1.0)
                    e_ = tb_ - traj_batch.bvalue
                    metric["loss"]["diag_ev_b"] = 1.0 - ((jnp.square(e_ - (e_ * m_).sum() / n_) * m_).sum() / n_) / jnp.maximum(
                        (jnp.square(tb_ - (tb_ * m_).sum() / n_) * m_).sum() / n_, 1e-8)
                # ICC of advantages: share of advantage variance common to the team at the same (t, env)
                nA, nE = env.num_agents, config["NUM_ENVS"]
                A3 = advantages.reshape(-1, nA, nE)
                M3 = af.reshape(-1, nA, nE)
                team = (A3 * M3).sum(1, keepdims=True) / jnp.maximum(M3.sum(1, keepdims=True), 1.0)
                mu_a = (A3 * M3).sum() / jnp.maximum(M3.sum(), 1.0)
                tot = (jnp.square(A3 - mu_a) * M3).sum()
                within = (jnp.square(A3 - team) * M3).sum()
                act = traj_batch.action
                can_att = traj_batch.avail_actions[..., env.num_movement_actions:].sum(-1) > 0
                ca = (alive & can_att).astype(jnp.float32)
                metric["loss"].update(
                    diag_adv_icc=1.0 - within / jnp.maximum(tot, 1e-8),
                    diag_att_rate=((act >= env.num_movement_actions) * ca).sum() / jnp.maximum(ca.sum(), 1.0),
                    diag_stop_rate=((act == env.num_movement_actions - 1) * af).sum() / jnp.maximum(af.sum(), 1.0),
                    diag_ep_len_proxy=traj_batch.global_done.mean(),
                    # between-agent reward spread at the same (t, env): 0 for the team reward, > 0 under ORACLE_REWARD
                    diag_rew_spread=traj_batch.reward.reshape(-1, nA, nE).std(1).mean() / jnp.maximum(jnp.abs(traj_batch.reward).mean(), 1e-8))
                metric["loss"].update(
                    diag_ev=ev(alive), diag_ev_dead=ev(~alive), diag_ev_start=ev(start),
                    diag_dead_frac=1.0 - af.mean(),
                    diag_tgt_p99=jnp.percentile(targets, 99), diag_tgt_p01=jnp.percentile(targets, 1),
                    diag_adv_alive=(jnp.abs(advantages) * af).sum() / jnp.maximum(af.sum(), 1),
                    diag_adv_dead=(jnp.abs(advantages) * (1 - af)).sum() / jnp.maximum((1 - af).sum(), 1),
                    diag_ws_absmax=jnp.abs(traj_batch.world_state).max(),
                    diag_obs_absmax=jnp.abs(traj_batch.obs).max(),
                    diag_vloss=loss_info["value_loss"], diag_ent=loss_info["entropy"],
                    diag_kl=loss_info["approx_kl"], diag_clip=loss_info["clip_frac"])
            if VALUE_NORM:
                metric["loss"].update(diag_vn_mu=vn_mu2, diag_vn_sd=vn_sd2)
            ep = metric["returned_episode"][:, :, 0]
            n_ep = jnp.maximum(ep.sum(), 1)
            metric = {"win_rate": (metric["returned_won_episode"][:, :, 0] * ep).sum() / n_ep,
                      "returns": (metric["returned_episode_returns"][:, :, 0] * ep).sum() / n_ep,
                      **{k: v for k, v in metric["loss"].items() if k.startswith(("cos_", "norm_", "churn_", "diag_"))}}
            update_steps = update_steps + 1
            if LRD:
                train_states = train_states + (rm_state,)
            if VALUE_NORM:
                train_states = train_states + (vn_state,)
            runner_state = (train_states, env_state, last_obs, last_done, hstates, rng)
            return (runner_state, update_steps), metric

        rng, _rng = jax.random.split(rng)
        runner_state = (
            (actor_train_state, critic_train_state) + ((rm_train_state,) if LRD else ())
            + ((jnp.zeros(3, jnp.float32),) if VALUE_NORM else ()),
            env_state,
            obsv,
            jnp.zeros((config["NUM_ACTORS"]), dtype=bool),
            (ac_init_hstate, cr_init_hstate),
            _rng,
        )
        E = config.get("CKPT_EVERY", 0)
        if not E:
            runner_state, metric = jax.lax.scan(
                _update_step, (runner_state, 0), None, config["NUM_UPDATES"]
            )
            return {"runner_state": runner_state, "metric": metric}

        def chunk(c, _):  # E updates, then emit the actor params as a checkpoint
            c, m = jax.lax.scan(_update_step, c, None, E)
            ts = c[0][0]
            if config.get("CKPT_FULL", False):  # also optimizer states and the critic: a PPO update can restart from here
                return c, (m, {nm: {"params": t.params, "opt_state": t.opt_state, "step": t.step}
                               for nm, t in (("actor", ts[0]), ("critic", ts[1]))})
            return c, (m, ts[0].params)
        runner_state, (metric, ckpts) = jax.lax.scan(
            chunk, (runner_state, 0), None, config["NUM_UPDATES"] // E
        )
        metric = jax.tree.map(lambda x: x.reshape(-1), metric)
        return {"runner_state": runner_state, "metric": metric, "ckpts": ckpts}

    return train

@hydra.main(version_base=None, config_path="config", config_name="mappo_homogenous_rnn_smax")
def main(config):

    config = OmegaConf.to_container(config)

    wandb.init(
        entity=config["ENTITY"],
        project=config["PROJECT"],
        tags=["MAPPO", "RNN", config["MAP_NAME"]],
        config=config,
        mode=config["WANDB_MODE"],
    )
    rng = jax.random.PRNGKey(config["SEED"])
    with jax.disable_jit(False):
        train_jit = jax.jit(make_train(config)) 
        out = train_jit(rng)

    
if __name__=="__main__":
    main()