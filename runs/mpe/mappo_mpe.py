"""Copied from JaxMARL v0.0.7 baselines/MAPPO/mappo_rnn_mpe.py. Changes: agent-specific (rolled) world state,
LEARNED_RD (learned additive per-agent reward decomposition, same as runs/smax/mappo_fed.py), metrics returned."""
"""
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
import chex

from flax.training.train_state import TrainState
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from stas_official import STASOfficial, episode_pos_mask
import distrax
import hydra
from omegaconf import DictConfig, OmegaConf
from functools import partial
import jaxmarl
from jaxmarl.wrappers.baselines import MPELogWrapper, JaxMARLWrapper
from jaxmarl.environments.multi_agent_env import MultiAgentEnv, State

import wandb
import functools
import matplotlib.pyplot as plt

    
class MPEWorldStateWrapper(JaxMARLWrapper):

    def __init__(self, env, critic_feat=(), local=False):


        # observation (the relational input of the LBF reward models) to that agent's critic input; () leaves it unchanged
        super().__init__(env)
        self.critic_feat = critic_feat
        self.local = local

    @partial(jax.jit, static_argnums=0)
    def reset(self,
              key):
        obs, env_state = self._env.reset(key)
        obs["world_state"] = self.world_state(obs)
        return obs, env_state
    
    @partial(jax.jit, static_argnums=0)
    def step(self,
             key,
             state,
             action):
        obs, env_state, reward, done, info = self._env.step(
            key, state, action
        )
        obs["world_state"] = self.world_state(obs)
        return obs, env_state, reward, done, info

    @partial(jax.jit, static_argnums=0)
    def world_state(self, obs):
        """ 
        For each agent: [agent obs, all other agent obs]
        """
        
        @partial(jax.vmap, in_axes=(0, None))
        def _roll_obs(aidx, all_obs):
            robs = jnp.roll(all_obs, -aidx, axis=0)
            robs = robs.flatten()
            return robs
            
        # own obs first, so the critic input is agent-specific and V can learn per-agent returns under LEARNED_RD
        all_obs = jnp.array([obs[agent] for agent in self._env.agents])
        ws = all_obs if self.local else _roll_obs(jnp.arange(self._env.num_agents), all_obs)
        return jnp.concatenate([ws, self._own_feat(all_obs)], -1) if self.critic_feat else ws

    def _own_feat(self, o):  # as the reward-model input of --rm-feat bin, without the action one-hot
        return lbf_own_feat(o, *self.critic_feat)
    
    def world_state_size(self):
        spaces = [self._env.observation_space(agent) for agent in self._env.agents]
        extra = self._own_feat(jnp.zeros((1, spaces[0].shape[-1]))).shape[-1] if self.critic_feat else 0
        return (spaces[0].shape[-1] if self.local else sum([space.shape[-1] for space in spaces])) + extra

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
        rnn_state = jnp.where(
            resets[:, np.newaxis],
            self.initialize_carry(*rnn_state.shape),
            rnn_state,
        )
        new_rnn_state, y = nn.GRUCell(features=ins.shape[1])(rnn_state, ins)
        return new_rnn_state, y

    @staticmethod
    def initialize_carry(batch_size, hidden_size):
        # Use a dummy key since the default state init fn is just zeros.
        cell = nn.GRUCell(features=hidden_size)
        return cell.initialize_carry(jax.random.PRNGKey(0), (batch_size, hidden_size))


def run_rnn(mod, hidden, x):
    """(--fast): ScannedRNN()(hidden, x) with the same parameters. The three input products of the GRU cell do not depend on the
    state, so they are one product before the scan, and its three state products are one product per step. Equal up to float rounding."""
    if not mod.config.get("FAST") or mod.is_initializing():
        return ScannedRNN()(hidden, x)
    (p,), (ins, resets) = mod.variables["params"]["ScannedRNN_0"].values(), x
    xi = ins @ jnp.concatenate([p[k]["kernel"] for k in ("ir", "iz", "in")], 1) + jnp.concatenate([p[k]["bias"] for k in ("ir", "iz", "in")])
    hs = gru_scan(jnp.concatenate([p[k]["kernel"] for k in ("hr", "hz", "hn")], 1), p["hn"]["bias"], xi, resets.astype(bool), hidden)  # only hn has a bias
    return hs[-1], hs


def _gru_parts(wh, bn, xi, hp):  # flax GRUCell: h' = (1 - u) n + u h, n = tanh(xn + r (hn + bn)); hp: previous state after the reset
    ar, az, an = jnp.split(hp @ wh, 3, -1)
    xr, xz, xn = jnp.split(xi, 3, -1)
    r_, u = nn.sigmoid(xr + ar), nn.sigmoid(xz + az)
    return r_, u, an + bn, jnp.tanh(xn + r_ * (an + bn))


@jax.custom_vjp
def gru_scan(wh, bn, xi, resets, h0):
    """States (T, C, H) of the GRU. The backward pass is written out (gru_bwd): the scan keeps one product per step, and the gradient of wh is
    one product over all steps instead of a sum accumulated inside the scan."""
    def step(h, z):
        hp = jnp.where(z[1][:, None], 0.0, h)
        _, u, _, n = _gru_parts(wh, bn, z[0], hp)
        h = (1.0 - u) * n + u * hp
        return h, h
    return jax.lax.scan(step, h0, (xi, resets))[1]


def _gru_fwd(wh, bn, xi, resets, h0):
    hs = gru_scan(wh, bn, xi, resets, h0)
    return hs, (wh, bn, xi, resets, h0, hs)


def _gru_bwd(res, g):
    wh, bn, xi, resets, h0, hs = res
    keep = (~resets)[..., None].astype(hs.dtype)
    hp = jnp.concatenate([h0[None], hs[:-1]]) * keep
    r_, u, m, n = _gru_parts(wh, bn, xi, hp)
    cn = (1.0 - u) * (1.0 - n * n)                                                      # d h' / d (input of tanh)
    cr, cz, ca = cn * m * r_ * (1.0 - r_), (hp - n) * u * (1.0 - u), cn * r_            # ... / d (inputs of r, u) and d (hn + bn)
    c = jnp.concatenate([cr, cz, ca], -1)

    def step(G, z):  # G: gradient of the state after this step
        g_, c_, u_, k_ = z
        G = G + g_
        return (jnp.tile(G, 3) * c_ @ wh.T + u_ * G) * k_, G
    G0, G = jax.lax.scan(step, jnp.zeros_like(h0), (g, c, u, keep), reverse=True)
    d = jnp.tile(G, 3) * c
    H = h0.shape[-1]
    return (jnp.einsum("tca,tcb->ab", hp, d), d[..., 2 * H:].sum((0, 1)), jnp.concatenate([d[..., :2 * H], G * cn], -1),
            np.zeros(resets.shape, jax.dtypes.float0), G0)


gru_scan.defvjp(_gru_fwd, _gru_bwd)


def _agent_dft(N):  # cos and sin of 2 pi f n / N, (2, N // 2 + 1, N)
    ang = 2 * np.pi * np.arange(N // 2 + 1)[:, None] * np.arange(N) / N
    return np.stack([np.cos(ang), np.sin(ang)])


def obs_dft(o, N):
    """Observations (T, N E, F), columns agent * E + env -> real DFT over the agents (freq, T, E, 2 F), the input of world_dense."""
    X = jnp.einsum("cfn,tnex->ftecx", jnp.asarray(_agent_dft(N), jnp.float32), o.reshape(o.shape[0], N, -1, o.shape[-1]))
    return X.reshape(X.shape[:3] + (-1,))


def world_dense(mod, features, x):
    """(--fast): first layer on the world state without building it. Column col = agent * E + env has the input
    [o_i, o_{i+1}, ...] (agents rolled), so kernel times input is a circular correlation over the agents: after a DFT over the agents it is
    one product per frequency (N = 32: 15 times fewer multiplications over all columns). x = (obs_dft, cols); cols None: all columns.
    Same parameters as nn.Dense on the world state; equal up to float rounding."""
    dense = nn.Dense(features, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0))  # created in both cases: it takes the name Dense_0
    if not isinstance(x, tuple):
        return dense(x)
    p, (X, cols), N = mod.variables["params"][dense.name], x, mod.config["N_AGENTS"]
    Q, T_, E_, F2 = X.shape
    cs = _agent_dft(N)
    C, D = jnp.einsum("cfn,nxh->cfxh", jnp.asarray(cs, jnp.float32), p["kernel"].reshape(N, F2 // 2, features))
    Y = X.reshape(Q, T_ * E_, F2) @ jnp.concatenate([jnp.concatenate([C, D], -1), jnp.concatenate([D, -C], -1)], 1)  # (freq, T E, [Re, Im])
    m = np.array([1.0 if f == 0 or 2 * f == N else 2.0 for f in range(Q)])[None, :, None] / N
    y = jnp.einsum("cfn,ftech->tneh", jnp.asarray(cs * m * np.array([1, -1])[:, None, None], jnp.float32), Y.reshape(Q, T_, E_, 2, features))
    y = y.reshape(T_, N * E_, features)
    return (y if cols is None else y[:, cols]) + p["bias"]


class ActorRNN(nn.Module):
    action_dim: Sequence[int]
    config: Dict

    @nn.compact
    def __call__(self, hidden, x):
        obs, dones = x
        if self.config.get("ACTOR_FEAT"):
            obs = jnp.concatenate([obs, lbf_own_feat(obs, *self.config["LBF_DIMS"])], -1)
        embedding = nn.Dense(
            self.config["FC_DIM_SIZE"], kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0)
        )(obs)
        embedding = nn.relu(embedding)

        rnn_in = (embedding, dones)
        hidden, embedding = run_rnn(self, hidden, rnn_in)

        actor_mean = nn.Dense(self.config["GRU_HIDDEN_DIM"], kernel_init=orthogonal(2), bias_init=constant(0.0))(
            embedding
        )
        actor_mean = nn.relu(actor_mean)
        action_logits = nn.Dense(
            self.action_dim, kernel_init=orthogonal(0.01), bias_init=constant(0.0)
        )(actor_mean)

        pi = distrax.Categorical(logits=action_logits)

        return hidden, pi


class CriticRNN(nn.Module):
    config: Dict
    
    @nn.compact
    def __call__(self, hidden, x):
        world_state, dones = x[:2]
        if self.config.get("GPAE", False):
            # GPAE (Kim et al., AAMAS 2026), ported unchanged from runs/smax/mappo_fed.py CriticRNN (CREDIT=gpae): one recurrent
            # critic on (world state, joint action) in which agent i's own one-hot action is replaced by its policy
            # probabilities, so each column's output is V_i(s, pi_i, a^{-i}); half the first layer embeds the state, half the
            # action vector (per-slot kernels). Columns are agent-major within whole envs (col = agent * E + env).
            N, A, H2 = self.config["N_AGENTS"], self.config["N_ACTIONS"], self.config["FC_DIM_SIZE"] // 2
            es = nn.relu(world_dense(self, H2, world_state))
            W = self.param("act_kernel", orthogonal(np.sqrt(2)), (N * A, H2)).reshape(N, A, H2)
            bias = self.param("act_bias", constant(0.0), (H2,))
            actions, probs = x[2], x[3]
            T_, C_ = actions.shape[:2]
            c = jnp.einsum("tnea,nah->tneh", jax.nn.one_hot(actions, A).reshape(T_, N, C_ // N, A), W)
            own = jnp.einsum("tnea,nah->tneh", probs.reshape(T_, N, C_ // N, A), W)
            ea = nn.relu((c.sum(1, keepdims=True) - c + own + bias).reshape(T_, C_, H2))
            hidden, embedding = run_rnn(self, hidden, (jnp.concatenate([es, ea], -1), dones))
            critic = nn.relu(nn.Dense(self.config["GRU_HIDDEN_DIM"], kernel_init=orthogonal(2), bias_init=constant(0.0))(embedding))
            return hidden, jnp.squeeze(nn.Dense(1, kernel_init=orthogonal(1.0), bias_init=constant(0.0))(critic), axis=-1)
        embedding = world_dense(self, self.config["FC_DIM_SIZE"], world_state)
        embedding = nn.relu(embedding)
        
        rnn_in = (embedding, dones)
        hidden, embedding = run_rnn(self, hidden, rnn_in)
        
        critic = nn.Dense(self.config["GRU_HIDDEN_DIM"], kernel_init=orthogonal(2), bias_init=constant(0.0))(
            embedding
        )
        critic = nn.relu(critic)
        critic = nn.Dense(1, kernel_init=orthogonal(1.0), bias_init=constant(0.0))(
            critic
        )
        value = jnp.squeeze(critic, axis=-1)
        if not self.config.get("PRD_SHARED", False):
            return hidden, value
        # PRD-MAPPO-shared (Kapoor et al., RLC 2024), ported unchanged from runs/smax/mappo_fed.py CriticRNN: columns are
        # agent-major within whole envs (col = agent * E + env). Q_i(o, a) attends over teammates' (local obs, action)
        # tokens with weights from local-observation embeddings only (feed-forward, as in our SMAX port); its attention
        # defines relevance. V_i(s, a^{-i}) = head on the recurrent world-state trunk with its own attention (a_i never enters).
        actions, obs = x[2], x[3]
        own = [lbf_own_feat(obs, *self.config["LBF_DIMS"])] if self.config.get("CRITIC_FEAT") else []
        nfa = self.config.get("PRD_OBS_NFA", 0)  # LBF: positions and levels / 10 (as in EntityRewardNet), action mask as is
        if nfa:  # raw LBF coordinates (up to ~20) made the initial attention nearly one-hot (entropy 0.31 / 0.11 of uniform at
            obs = obs.at[..., :nfa].multiply(0.1)  # N = 8 / 16 vs 0.999 / 0.993 scaled); the paper's tanh embeddings start near uniform
        N = self.config["N_AGENTS"]
        a1h = jax.nn.one_hot(actions, self.config["N_ACTIONS"])
        tok = nn.relu(nn.Dense(self.config["FC_DIM_SIZE"], kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0))(
            jnp.concatenate([embedding, a1h], -1)))
        T_, C_ = tok.shape[:2]
        tok4 = tok.reshape(T_, N, C_ // N, -1)
        eye = jnp.eye(N, dtype=bool)

        def attend(nm, e):  # e (T, C, F) -> (T, E, N_i, N_j), rows sum to 1 over j != i, w_ii = 0
            e4 = e.reshape(T_, N, C_ // N, -1)
            q_ = nn.Dense(64, name=f"{nm}_q")(e4)
            k_ = nn.Dense(64, name=f"{nm}_k")(e4)
            lg = jnp.einsum("tieh,tjeh->teij", q_, k_) / 8.0
            return jax.nn.softmax(jnp.where(eye, -1e9, lg), -1)
        pool = lambda w, v4: jnp.einsum("teij,tjef->tief", w, v4).reshape(T_, C_, -1)
        loo = pool(attend("attn_v", embedding), tok4)
        eo = nn.relu(nn.Dense(self.config["FC_DIM_SIZE"], kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0),
                              name="emb_q")(jnp.concatenate([obs] + own, -1)))  # local observation of each agent
        tq = nn.relu(nn.Dense(self.config["FC_DIM_SIZE"], kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0),
                              name="tok_q")(jnp.concatenate([eo, a1h], -1)))
        wq = attend("attn_q", eo)
        hq = nn.relu(nn.Dense(self.config["GRU_HIDDEN_DIM"], kernel_init=orthogonal(2), bias_init=constant(0.0), name="hq")(
            jnp.concatenate([tq, pool(wq, tq.reshape(T_, N, C_ // N, -1))], -1)))
        q = jnp.squeeze(nn.Dense(1, kernel_init=orthogonal(1.0), bias_init=constant(0.0), name="q_out")(hq), axis=-1)
        hb = nn.relu(nn.Dense(self.config["GRU_HIDDEN_DIM"], kernel_init=orthogonal(2), bias_init=constant(0.0))(
            jnp.concatenate([embedding, loo], -1)))
        b = jnp.squeeze(nn.Dense(1, kernel_init=orthogonal(1.0), bias_init=constant(0.0))(hb), axis=-1)
        return hidden, value, b, q, wq.transpose(0, 2, 1, 3).reshape(T_, C_, N)  # attention rows per column

def lbf_feat_rel(x, nF, nA, G):
    """(--rm-feat rel): LBF reward-model input [food (y, x, lvl) x nF, agents (y, x, lvl) x nA (self first), rest]
    -> positions scaled by the grid size, offsets and Manhattan distances from self to every food and other agent, levels,
    rest (action mask, action one-hot). Generic grid features: no LBF rule (adjacency, loading) is coded in. The raw input
    has coordinates up to G - 1 next to 0/1 entries, and the online fit reached held-out R^2 ~ 0.3."""
    fo = x[..., :3 * nF].reshape(x.shape[:-1] + (nF, 3))
    ag = x[..., 3 * nF:3 * (nF + nA)].reshape(x.shape[:-1] + (nA, 3))
    rest = x[..., 3 * (nF + nA):]
    me = ag[..., :1, :2]
    fp = (fo[..., 2:3] > 0).astype(x.dtype)
    fd = (fo[..., :2] - me) * fp / G
    od = (ag[..., 1:, :2] - me) / G
    parts = [fo[..., :2] * fp / G, fd, jnp.abs(fd).sum(-1, keepdims=True), fo[..., 2:3] / 4.0, fp, ag[..., :2] / G,
             ag[..., 2:3] / 4.0, od, jnp.abs(od).sum(-1, keepdims=True)]
    return jnp.concatenate([z.reshape(z.shape[:-2] + (-1,)) for z in parts] + [rest], -1)


def lbf_feat_bin(x, nF, nA, G=None):
    """(--rm-feat bin): like lbf_feat_rel without absolute positions; the Manhattan distance from self to every
    food and other agent enters as one-hot bins 0, 1, 2, 3, >= 4 (relational encoding: small exact distances are separate
    inputs instead of points on a 1/G scale). Offline (pooled dump, held-out envs) this doubled the R^2 of every model
    class (additive 0.22 -> 0.51 at 2400 steps)."""
    fo = x[..., :3 * nF].reshape(x.shape[:-1] + (nF, 3))
    ag = x[..., 3 * nF:3 * (nF + nA)].reshape(x.shape[:-1] + (nA, 3))
    rest = x[..., 3 * (nF + nA):]
    me = ag[..., :1, :2]
    fp = (fo[..., 2:3] > 0).astype(x.dtype)
    b = lambda dd: jax.nn.one_hot(jnp.clip(dd, 0, 4).astype(jnp.int32), 5)
    parts = [b(jnp.abs(fo[..., :2] - me).sum(-1)) * fp, fo[..., 2:3] / 4.0, fp, b(jnp.abs(ag[..., 1:, :2] - me).sum(-1)),
             ag[..., 1:, 2:3] / 4.0]
    return jnp.concatenate([z.reshape(z.shape[:-2] + (-1,)) for z in parts] + [ag[..., 0, 2:3] / 4.0, rest], -1)


def lbf_own_feat(o, nF, nA, nAct):
    """lbf_feat_bin of an observation, without the action one-hot that the reward models append."""
    return lbf_feat_bin(jnp.concatenate([o, jnp.zeros(o.shape[:-1] + (nAct,))], -1), nF, nA)[..., :-nAct]


def rm_feat(x, feat):
    if not feat:
        return x
    return (lbf_feat_bin if feat[0] == "bin" else lbf_feat_rel)(x, *feat[1:])


class RewardNet(nn.Module):
    """Per-agent contribution d_i = f(obs_i, a_i); trained so that sum_i d_i matches the team reward."""
    ln: bool = False  # LayerNorm before each ReLU: keeps units alive (LBF N=16: 99% of layer-2 ReLUs died without it)
    leaky: bool = False  # leaky ReLU (slope 0.01): dead units still get gradient
    feat: tuple = ()

    @nn.compact
    def __call__(self, x):
        x = rm_feat(x, self.feat)
        act = (lambda z: nn.relu(nn.LayerNorm()(z))) if self.ln else (nn.leaky_relu if self.leaky else nn.relu)
        h = act(nn.Dense(128)(x))
        h = act(nn.Dense(128)(h))
        return nn.Dense(1, kernel_init=constant(0.0), bias_init=constant(0.0))(h).squeeze(-1)  # start at d_i = 0


class BaseJointRewardNet(nn.Module):
    """(LBF baselines, same models as runs/smax/mappo_fed.py): Dr.ReinforceR-style R(s, a_joint) with per-agent
    action embeddings; s is the concatenation of every agent's reward-model observation features."""
    n_agents: int
    n_actions: int

    def setup(self):
        self.emb = self.param("emb", nn.initializers.normal(0.1), (self.n_agents, self.n_actions, 128))
        self.ds, self.d1 = nn.Dense(128), nn.Dense(128)
        self.out = nn.Dense(1, kernel_init=constant(0.0), bias_init=constant(0.0))

    def _h0(self, s, a):
        ea = self.emb[jnp.arange(self.n_agents), a]
        return self.ds(s) + ea.sum(-2), ea

    def _head(self, h0):
        return self.out(nn.relu(self.d1(nn.relu(h0)))).squeeze(-1)

    def __call__(self, s, a):
        return self._head(self._h0(s, a)[0])

    def counterfactual(self, s, a):  # (..., N, A): R with agent i's action replaced by c
        h0, ea = self._h0(s, a)
        return self._head(h0[..., None, None, :] - ea[..., :, None, :] + self.emb)


class BaseLidrNet(nn.Module):
    """LIDR-style R(s, o_i, .) with one output per action (MLP; the LIDR paper uses attention)."""
    n_out: int

    @nn.compact
    def __call__(self, x):
        h = nn.relu(nn.Dense(128)(x))
        h = nn.relu(nn.Dense(128)(h))
        return nn.Dense(self.n_out, kernel_init=constant(0.0), bias_init=constant(0.0))(h)


class EntityRewardNet(nn.Module):
    """LBF team-reward model with entity structure: each food's reward = g(food, sum_i e(food, agent_i, action_i)),
    team reward = sum over foods. Input packs agent 0's vector view (foods (x, y, level) x F, then agents x N, own first)
    and every agent's action one-hot (agent order matches: agent 0 first, then 1..N-1)."""
    n_food: int
    n_agents: int
    n_act: int

    @nn.compact
    def __call__(self, x):
        F, N, A = self.n_food, self.n_agents, self.n_act
        lead = x.shape[:-1]
        food = x[..., :3 * F].reshape(lead + (F, 3)) / 10.0
        ag = x[..., 3 * F:3 * F + 3 * N].reshape(lead + (N, 3)) / 10.0
        msk = x[..., 3 * F + 3 * N:3 * F + 3 * N + N * A].reshape(lead + (N, A))  # each agent's action mask (load possible?)
        ag = jnp.concatenate([ag, msk], -1)
        act = x[..., 3 * F + 3 * N + N * A:].reshape(lead + (N, A))
        fk = jnp.broadcast_to(food[..., :, None, :], lead + (F, N, 3))
        ai = jnp.broadcast_to(ag[..., None, :, :], lead + (F, N, 3 + A))
        aa = jnp.broadcast_to(act[..., None, :, :], lead + (F, N, A))
        z = jnp.concatenate([fk, ai, aa, fk[..., :2] - ai[..., :2]], -1)
        e = nn.Dense(64)(nn.relu(nn.Dense(64)(z)))              # pair message food k <- agent i (with its action)
        h = jnp.concatenate([food, e.sum(-2)], -1)              # summed contributions, then a nonlinear threshold
        r = nn.Dense(1, kernel_init=constant(0.0), bias_init=constant(0.0))(nn.relu(nn.Dense(64)(nn.relu(nn.Dense(64)(h)))))
        return r[..., 0].sum(-1)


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
    bvalue: jnp.ndarray = None  # PRD_SHARED: V_i(s, a^{-i})
    qvalue: jnp.ndarray = None  # PRD_SHARED: attention Q_i(o, a) of the team return
    attn: jnp.ndarray = None  # PRD_SHARED: Q's attention row w_i. over teammates (N per column, w_ii = 0)


def batchify(x: dict, agent_list, num_actors):
    x = jnp.stack([x[a] for a in agent_list])
    return x.reshape((num_actors, -1))


def unbatchify(x: jnp.ndarray, agent_list, num_envs, num_actors):
    x = x.reshape((num_actors, num_envs, -1))
    return {a: x[i] for i, a in enumerate(agent_list)}


def make_train(config):
    if config["ENV_NAME"] == "lbf":  # jumanji LBF behind the JaxMARL interface
        from lbf_env import LBF
        env = LBF(**config["ENV_KWARGS"])
    elif config["ENV_NAME"] == "rware":  # jumanji RobotWarehouse, per-agent delivery rewards (rware_env.py)
        from rware_env import RWARE
        env = RWARE(**config["ENV_KWARGS"])
    else:
        env = jaxmarl.make(config["ENV_NAME"], **config["ENV_KWARGS"])
    config["NUM_ACTORS"] = env.num_agents * config["NUM_ENVS"]
    config["NUM_UPDATES"] = (
        config["TOTAL_TIMESTEPS"] // config["NUM_STEPS"] // config["NUM_ENVS"]
    )
    config["MINIBATCH_SIZE"] = (
        config["NUM_ACTORS"] * config["NUM_STEPS"] // config["NUM_MINIBATCHES"]
    )
    config["CLIP_EPS"] = config["CLIP_EPS"] / env.num_agents if config["SCALE_CLIP_EPS"] else config["CLIP_EPS"]

    LRD = config.get("LEARNED_RD", False)
    if config.get("RM_STEPS_AUTO", False):  # RM gradient steps proportional to the batch size (one per 128 transitions)
        config["RM_STEPS"] = max(1, config["NUM_ENVS"] * config["NUM_STEPS"] // 128)
    config["N_ACTIONS"] = env.action_space(env.agents[0]).n
    config["N_AGENTS"] = env.num_agents
    PRD = config.get("PRD_SHARED", False)  # PRD-MAPPO-shared baseline (same as runs/smax/mappo_fed.py with CREDIT=td)
    assert not PRD or (config.get("INDIV_TO_TEAM", False) and not (LRD or config.get("CF_SIM", False) or config.get("ORACLE_REWARD", False))), \
        "PRD_SHARED splits the team reward (mean of the individual rewards)"
    assert not PRD or config["NUM_ENVS"] % config["NUM_MINIBATCHES"] == 0
    GPAE = config.get("GPAE", False)  # GPAE baseline: per-agent critic V_i(s, pi_i, a^-i), plain GAE on it (key absent by default)
    assert not GPAE or not (PRD or LRD or config.get("CF_SIM", False) or config.get("ORACLE_REWARD", False))
    assert not GPAE or config["NUM_ENVS"] % config["NUM_MINIBATCHES"] == 0
    # PRD_SPLIT "none" is a control: the same critic (V, attention b and Q) and per-agent GAE on b, but every agent keeps the
    # team reward (no attention split), so a gap to "reward" is due to the split itself
    assert not PRD or config.get("PRD_SPLIT", "reward") in ("reward", "return", "none")
    if PRD and config["ENV_NAME"] == "lbf":
        config["PRD_OBS_NFA"] = 3 * (config["ENV_KWARGS"]["num_food"] + env.num_agents)
    if config.get("ACTOR_FEAT") or config.get("CRITIC_FEAT"):
        config["LBF_DIMS"] = (config["ENV_KWARGS"]["num_food"], env.num_agents, config["N_ACTIONS"])
    base_env = env  # unwrapped env (LBF simulator counterfactuals)
    env = MPEWorldStateWrapper(env, (config["ENV_KWARGS"]["num_food"], env.num_agents, config["N_ACTIONS"])
                               if config.get("CRITIC_FEAT") == "bin" else (),
                               local=config.get("CRITIC_LOCAL", False))
    env = MPELogWrapper(env)

    FAST = config.get("FAST", False)
    CIRC = FAST and env.num_agents >= 16
    assert not FAST or (config.get("LEAN") and not config.get("CRITIC_FEAT") and not config.get("CRITIC_LOCAL"))

    def _lean_world_state(obs, cols):
        """(--lean): the world state MPEWorldStateWrapper gives to columns cols (col = agent * E + env), rebuilt
        from the stored observations. Stored, it repeats every observation N times (LBF N = 32: 13 GB per copy)."""
        if env.local:
            ws = obs[:, cols]
        else:
            nA_, E_ = env.num_agents, config["NUM_ENVS"]
            src = ((cols[:, None] // E_ + jnp.arange(nA_)) % nA_) * E_ + cols[:, None] % E_  # own observation first
            ws = obs[:, src].reshape(obs.shape[0], cols.shape[0], -1)
        return jnp.concatenate([ws, lbf_own_feat(obs[:, cols], *env.critic_feat)], -1) if env.critic_feat else ws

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
        ac_init_x = (
            jnp.zeros((1, config["NUM_ENVS"], env.observation_space(env.agents[0]).shape[0])),
            jnp.zeros((1, config["NUM_ENVS"])),
        )
        ac_init_hstate = ScannedRNN.initialize_carry(config["NUM_ENVS"], config["GRU_HIDDEN_DIM"])
        actor_network_params = actor_network.init(_rng_actor, ac_init_hstate, ac_init_x)
        
        cr_init_x = (
            jnp.zeros((1, config["NUM_ENVS"], env.world_state_size(),)),  #  + env.observation_space(env.agents[0]).shape[0]
            jnp.zeros((1, config["NUM_ENVS"])),
        )
        cr_init_hstate = ScannedRNN.initialize_carry(config["NUM_ENVS"], config["GRU_HIDDEN_DIM"])
        if PRD:  # one env worth of columns so the agent reshape is valid; Q also takes actions and local observations
            nA_ = env.num_agents
            cr_init_x = (jnp.zeros((1, nA_, env.world_state_size())), jnp.zeros((1, nA_)), jnp.zeros((1, nA_), jnp.int32),
                         jnp.zeros((1, nA_, env.observation_space(env.agents[0]).shape[0])))
            cr_init_hstate = ScannedRNN.initialize_carry(nA_, config["GRU_HIDDEN_DIM"])
        elif GPAE:  # one env worth of columns; the critic also takes the joint action and each agent's policy probabilities
            nA_ = env.num_agents
            cr_init_x = (jnp.zeros((1, nA_, env.world_state_size())), jnp.zeros((1, nA_)), jnp.zeros((1, nA_), jnp.int32),
                         jnp.zeros((1, nA_, config["N_ACTIONS"])))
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
            _ft = ((config["RM_FEAT"], config["ENV_KWARGS"]["num_food"], env.num_agents, float(config["ENV_KWARGS"]["grid_size"]))
                   if config.get("RM_FEAT") in ("rel", "bin") else ())
            reward_net = RewardNet(ln=config.get("RM_LN", False), leaky=config.get("RM_LEAKY", False), feat=_ft)
            rng, _rng_rm = jax.random.split(rng)
            rm_x0 = jnp.zeros((1, env.observation_space(env.agents[0]).shape[0] + config["N_ACTIONS"]))
            _RB = config.get("RM_BASE")
            if _RB:
                _fo = lambda o: (lbf_feat_bin(jnp.concatenate([o, jnp.zeros(o.shape[:-1] + (config["N_ACTIONS"],))], -1), *_ft[1:])[..., :-config["N_ACTIONS"]]
                                 if _ft and _ft[0] == "bin" else o)
                _Fo = int(_fo(jnp.zeros((1, env.observation_space(env.agents[0]).shape[0]))).shape[-1])
                nAg, nAc = env.num_agents, config["N_ACTIONS"]
                if _RB == "dr":
                    reward_net = BaseJointRewardNet(nAg, nAc)
                elif _RB == "lidr":
                    reward_net = BaseLidrNet(nAc)
                else:
                    reward_net = STASOfficial(nAg, nAc, layers=config.get("RM_STAS_LAYERS", 3), max_len=config["NUM_STEPS"],
                                              ep_len=base_env.max_steps if FAST else 0)
            if config.get("CF_LEARNED", False):  # joint input: global view + every agent's action
                rm_x0 = jnp.zeros((1, env.observation_space(env.agents[0]).shape[0] + 2 * env.num_agents * config["N_ACTIONS"]))
            if config.get("CF_MODEL") == "entity":
                nF = config["ENV_KWARGS"]["num_food"]
                reward_net = EntityRewardNet(nF, env.num_agents, config["N_ACTIONS"])
                rm_x0 = jnp.zeros((1, 3 * (nF + env.num_agents) + 2 * env.num_agents * config["N_ACTIONS"]))
            rm_params0 = ((reward_net.init(_rng_rm, jnp.zeros((1, nAg * _Fo)), jnp.zeros((1, nAg), jnp.int32)) if _RB == "dr"
                                else reward_net.init(_rng_rm, jnp.zeros((1, (nAg + 1) * _Fo))) if _RB == "lidr"
                                else reward_net.init({"params": _rng_rm, "coalition": jax.random.fold_in(_rng_rm, 1), "dropout": jax.random.fold_in(_rng_rm, 2)},
                                                     jnp.zeros((1, nAg, 2, _Fo)), jnp.zeros((1, nAg, 2), jnp.int32), jnp.zeros((1, 2), jnp.int32),
                                                     jnp.ones((1, 2, 2)))) if _RB
                          else reward_net.init(_rng_rm, rm_x0))
            rm_train_state = TrainState.create(apply_fn=reward_net.apply, params=rm_params0,
                                               tx=optax.chain(optax.add_decayed_weights(1e-5), optax.adam(5e-4)) if _RB == "stas"  # official STAS optimizer
                                               else optax.chain(  # RM_CLIP: bound each step (sparse-reward LBF N=16 collapsed)
                                                   optax.clip_by_global_norm(config["RM_CLIP"]) if config.get("RM_CLIP") else optax.identity(),
                                                   optax.adam(config.get("RM_LR", 1e-3))))

        # INIT ENV
        rng, _rng = jax.random.split(rng)
        reset_rng = jax.random.split(_rng, config["NUM_ENVS"])
        obsv, env_state = jax.vmap(env.reset, in_axes=(0,))(reset_rng)
        ac_init_hstate = ScannedRNN.initialize_carry(config["NUM_ACTORS"], config["GRU_HIDDEN_DIM"])
        cr_init_hstate = ScannedRNN.initialize_carry(config["NUM_ACTORS"], config["GRU_HIDDEN_DIM"])

        # TRAIN LOOP
        def _update_step(update_runner_state, unused):
            # COLLECT TRAJECTORIES
            runner_state, update_steps = update_runner_state
            
            def _env_step(runner_state, unused):
                train_states, env_state, last_obs, last_done, hstates, rng = runner_state

                # SELECT ACTION
                rng, _rng = jax.random.split(rng)
                obs_batch = batchify(last_obs, env.agents, config["NUM_ACTORS"])
                ac_in = (
                    obs_batch[np.newaxis, :],
                    last_done[np.newaxis, :],
                )
                ac_hstate, pi = actor_network.apply(train_states[0].params, hstates[0], ac_in)
                action = pi.sample(seed=_rng)
                log_prob = pi.log_prob(action)
                env_act = unbatchify(
                    action, env.agents, config["NUM_ENVS"], env.num_agents
                )
                # VALUE
                # output of wrapper is (num_envs, num_agents, world_state_size)
                # swap axes to (num_agents, num_envs, world_state_size) before reshaping to (num_actors, world_state_size)
                world_state = last_obs["world_state"].swapaxes(0,1)  
                world_state = world_state.reshape((config["NUM_ACTORS"],-1))
                cr_in = (
                    world_state[None, :],
                    last_done[np.newaxis, :],
                )
                bval, qval, attn = None, None, None
                if FAST:
                    cr_hstate, value = hstates[1], None
                elif PRD:
                    cr_hstate, value, bval, qval, attn = critic_network.apply(train_states[1].params, hstates[1], cr_in + (action, obs_batch[None]))
                    bval, qval, attn = bval.squeeze(0), qval.squeeze(0), attn.squeeze(0)
                elif GPAE:
                    cr_hstate, value = critic_network.apply(train_states[1].params, hstates[1], cr_in + (action, pi.probs))
                else:
                    cr_hstate, value = critic_network.apply(train_states[1].params, hstates[1], cr_in)

                # STEP ENV
                rng, _rng = jax.random.split(rng)
                if config.get("CF_SIM", False) or config.get("CF_DIAG", False):  # simulator difference rewards: team reward minus the noop counterfactual
                    cf_r = jax.vmap(base_env.cf_noop_rewards)(env_state.env_state, env_act)  # (E, nA)
                if config.get("CF_DIAG_COND", False):
                    cf_load_r = jax.vmap(lambda s_, a_: base_env.cf_act_rewards(s_, a_, 5))(env_state.env_state, env_act)  # (E, nA)
                if config.get("CF_BIAS_REL", 0.0) and config.get("CF_BIAS_SET", "load") == "toward":
                    bias_sel = jax.vmap(base_env.toward_food)(env_state.env_state, env_act)  # (E, nA), state before the step
                rng_step = jax.random.split(_rng, config["NUM_ENVS"])
                obsv, env_state, reward, done, info = jax.vmap(
                    env.step, in_axes=(0, 0, 0)
                )(rng_step, env_state, env_act)
                info = {k: v for k, v in info.items() if getattr(v, "ndim", 0) == 2}  # per-agent arrays only (JaxNav adds per-env scalars and a dict)
                info = jax.tree.map(lambda x: x.reshape((config["NUM_ACTORS"])), info)
                done_batch = batchify(done, env.agents, config["NUM_ACTORS"]).squeeze()
                reward_batch = batchify(reward, env.agents, config["NUM_ACTORS"]).squeeze()
                if config.get("INDIV_TO_TEAM", False):  # env gives individual rewards; train on their mean (team reward)
                    nA_, E_ = env.num_agents, config["NUM_ENVS"]
                    info = {**info, "oracle_d": reward_batch / nA_}  # exact additive split of the team reward
                    if config.get("EXACT_CREDIT_ORACLE", False):  # RWARE: every delivery is made by one agent, so the exact credit
                        # (the cf_d of the LBF diagnostics, team-mean units) is the individual reward / N; on random rollouts it
                        # equals the simulator noop counterfactual on every agent-step (rware_check.py)
                        info = {**info, "cf_d": reward_batch / nA_}
                    if config.get("CF_DIAG", False):  # simulator counterfactual credit per agent, to validate learned credit
                        info = {**info, "cf_d": (reward_batch.reshape(nA_, E_).mean(0)[None] - cf_r.T).reshape(-1)}
                    if config.get("CF_DIAG_COND", False):
                        info = {**info, "cf_dload": (cf_load_r.T - cf_r.T).reshape(-1),
                                "pi_p": pi.probs.reshape(config["NUM_ACTORS"], -1)}
                    if config.get("CF_SIM", False):
                        D = reward_batch.reshape(nA_, E_).mean(0)[None] - cf_r.T  # (nA, E) exact no-op counterfactual credit
                        a_mag, p_false = config.get("CF_NOISE_MAG", 0.0), config.get("CF_FALSE_P", 0.0)
                        r_false = config.get("CF_FALSE_REL", 0.0)
                        if a_mag or p_false or r_false:  # dose-response: inject learned-model-like errors into the exact credit
                            rng, k1, k2, k3 = jax.random.split(rng, 4)
                            nzm = jnp.abs(D) > 1e-6
                            ref = (jnp.abs(D) * nzm).sum() / jnp.maximum(nzm.sum(), 1)
                            D0 = D
                            if r_false:  # size-matched spurious credit: E[sum e^2] = p * n_zero * ref^2 = r_false * sum D^2 at this step
                                p_false = jnp.minimum(1.0, r_false * jnp.square(D).sum() / jnp.maximum((~nzm).sum() * ref ** 2, 1e-12))
                            D = D * (1 + a_mag * jax.random.normal(k1, D.shape))
                            fp = (~nzm) & (jax.random.uniform(k2, D.shape) < p_false)
                            D = D + fp * ref * jax.random.normal(k3, D.shape)
                            info = {**info, "inj_e2": jnp.square(D - D0).reshape(-1), "inj_d2": jnp.square(D0).reshape(-1),
                                    "inj_e1": jnp.abs(D - D0).reshape(-1), "inj_d1": jnp.abs(D0).reshape(-1),
                                    "inj_fp": fp.astype(jnp.float32).reshape(-1), "inj_z": (~nzm).astype(jnp.float32).reshape(-1)}
                        elif config.get("CF_BIAS_REL", 0.0):
                            # agent-steps whose action is in the subset (LOAD, or a move toward food), so E[e | x, a_i] depends on a_i.
                            # Size-matched as --cf-false-rel: E[sum e^2] = p * n_elig * ref^2 = r * sum D^2 at every step
                            # (|eps| has E eps^2 = 1, the same per-event size as the zero-mean spurious credit).
                            rng, kb1, kb2 = jax.random.split(rng, 3)
                            nzm = jnp.abs(D) > 1e-6
                            ref = (jnp.abs(D) * nzm).sum() / jnp.maximum(nzm.sum(), 1)
                            D0 = D
                            sel = (action.reshape(nA_, E_) == 5) if config.get("CF_BIAS_SET", "load") == "load" else bias_sel.T
                            elig = (~nzm) & sel
                            p_b = jnp.minimum(1.0, config["CF_BIAS_REL"] * jnp.square(D).sum() / jnp.maximum(elig.sum() * ref ** 2, 1e-12))
                            fp = elig & (jax.random.uniform(kb1, D.shape) < p_b)
                            D = D + fp * ref * jnp.abs(jax.random.normal(kb2, D.shape))
                            info = {**info, "inj_e2": jnp.square(D - D0).reshape(-1), "inj_d2": jnp.square(D0).reshape(-1),
                                    "inj_e1": jnp.abs(D - D0).reshape(-1), "inj_d1": jnp.abs(D0).reshape(-1),
                                    "inj_fp": fp.astype(jnp.float32).reshape(-1), "inj_z": (~nzm).astype(jnp.float32).reshape(-1),
                                    "inj_elig": elig.astype(jnp.float32).reshape(-1), "inj_es": (D - D0).reshape(-1),
                                    "inj_pcap": jnp.broadcast_to((p_b >= 1.0).astype(jnp.float32), (nA_ * E_,)),
                                    "inj_sel": sel.astype(jnp.float32).reshape(-1)}
                        reward_batch = D.reshape(-1)
                    elif not config.get("ORACLE_REWARD", False):  # oracle = the individual rewards themselves
                        reward_batch = jnp.tile(reward_batch.reshape(nA_, E_).mean(0), nA_)
                if (GPAE or config.get("RM_BASE") == "dr" or config.get("RM_ACTCENTER") or config.get("RM_STATEONLY") or config.get("RM_PBSTATE")) and "pi_p" not in info:
                    info = {**info, "pi_p": pi.probs.reshape(config["NUM_ACTORS"], -1)}
                transition = Transition(
                    jnp.tile(done["__all__"], env.num_agents),
                    last_done,
                    action.squeeze(),
                    None if FAST else value.squeeze(),
                    reward_batch,
                    log_prob.squeeze(),
                    obs_batch,
                    None if config.get("LEAN") else world_state,
                    info,
                    bval,
                    qval,
                    attn,
                )
                runner_state = (train_states, env_state, obsv, done_batch, (ac_hstate, cr_hstate), rng)
                return runner_state, transition

            initial_hstates = runner_state[-2]
            runner_state, traj_batch = jax.lax.scan(
                _env_step, runner_state, None, config["NUM_STEPS"]
            )
            if FAST:
                _obs, _all = traj_batch.obs, jnp.arange(config["NUM_ACTORS"])
                X_obs = obs_dft(_obs, env.num_agents) if CIRC else None
                cr_h, *v_ = critic_network.apply(
                    runner_state[0][1].params, initial_hstates[1], ((X_obs, None) if CIRC else _lean_world_state(_obs, _all), traj_batch.done)
                    + ((traj_batch.action, _obs) if PRD else (traj_batch.action, traj_batch.info["pi_p"]) if GPAE else ()))
                traj_batch = traj_batch._replace(**dict(zip(("value", "bvalue", "qvalue", "attn"), v_)))
                runner_state = runner_state[:-2] + ((runner_state[-2][0], cr_h), runner_state[-1])
            
            # CALCULATE ADVANTAGE
            train_states, env_state, last_obs, last_done, hstates, rng = runner_state
            if LRD:  # relabel with the split fitted on previous batches, trusted as far as it explains the team reward
                rm_state, train_states = train_states[2], train_states[:2]
                nA, E_ = env.num_agents, config["NUM_ENVS"]
                x = jnp.concatenate([traj_batch.obs, jax.nn.one_hot(traj_batch.action, config["N_ACTIONS"])], -1)
                nt = 1.0 - traj_batch.global_done.reshape(-1, nA, E_)[:, 0].astype(jnp.float32)
                r_team = traj_batch.reward.reshape(-1, nA, E_)[:, 0]
                n_nt = jnp.maximum(nt.sum(), 1.0)
                sst = (jnp.square(r_team - (r_team * nt).sum() / n_nt) * nt).sum() / n_nt
                # RM_TNORM: the net predicts the reward in units of the batch team-reward std (target normalization);
                # tiny rewards (LBF, std ~1e-3) are otherwise too small for Adam-sized steps. RM_NORM alone is a no-op.
                rs = jnp.sqrt(jnp.maximum(sst, 1e-12)) if config.get("RM_TNORM", False) else 1.0
                if config.get("CF_LEARNED", False):  # learned joint reward model R(s, a); credit = R(s,a) - R(s, a with i -> noop)
                    obs4 = traj_batch.obs.reshape(-1, nA, E_, traj_batch.obs.shape[-1])
                    s_g = obs4[:, 0]  # agent 0's view holds every agent and food (LBF fov = grid)
                    if config.get("CF_MODEL") == "entity":
                        s_g = s_g[..., :3 * (config["ENV_KWARGS"]["num_food"] + nA)]  # drop the action mask
                    a_oh = jax.nn.one_hot(traj_batch.action.reshape(-1, nA, E_).astype(jnp.int32).transpose(0, 2, 1), config["N_ACTIONS"])
                    m_all = obs4[..., -config["N_ACTIONS"]:].transpose(0, 2, 1, 3).reshape(s_g.shape[:2] + (-1,))  # every agent's action mask
                    rm_pj = lambda p, aoh: reward_net.apply(p, jnp.concatenate([s_g, m_all, aoh.reshape(aoh.shape[:2] + (-1,))], -1))  # (T, E)
                    noop = jax.nn.one_hot(0, config["N_ACTIONS"])
                    rm_loss = lambda p: jnp.mean(jnp.square(rm_pj(p, a_oh) - r_team))  # every step: rewards are real at episode ends too
                    r2 = 1.0 - rm_loss(rm_state.params) / jnp.maximum(jnp.var(r_team), 1e-8)
                    cf_r = jax.lax.map(lambda i: rm_pj(rm_state.params, a_oh.at[:, :, i].set(noop)), jnp.arange(nA))  # (nA, T, E); map keeps memory flat
                    dh = (rm_pj(rm_state.params, a_oh)[None] - cf_r).transpose(1, 0, 2)  # (T, nA, E) difference rewards
                    dcred = dh
                    beta = jnp.float32(1.0)
                    if config.get("CF_EVENT_GATE", False):  # credit only on steps where the team reward is non-zero (removes spurious credit)
                        dh = dh * (jnp.abs(r_team) > 1e-8)[:, None, :]
                        dcred = dh
                    dhat_cf = dcred
                    if config.get("RM_GATE_CF", False):  # trust the counterfactual split only as far as the model explains the reward
                        beta = jnp.clip(r2, 0.0, 1.0)
                    r_train = (1 - beta) * r_team[:, None] + beta * dh
                    traj_batch = traj_batch._replace(reward=r_train.reshape(traj_batch.reward.shape))
                    rm_diag = dict(diag_rm_r2=r2, diag_rm_beta=beta)
                elif config.get("RM_BASE"):
                    _RB = config["RM_BASE"]
                    nAct = config["N_ACTIONS"]
                    _ftb = ((config["RM_FEAT"], config["ENV_KWARGS"]["num_food"], nA, float(config["ENV_KWARGS"]["grid_size"]))
                            if config.get("RM_FEAT") in ("rel", "bin") else ())
                    fo = (lbf_feat_bin(jnp.concatenate([traj_batch.obs, jnp.zeros(traj_batch.obs.shape[:-1] + (nAct,))], -1), *_ftb[1:])[..., :-nAct]
                          if _ftb and _ftb[0] == "bin" else traj_batch.obs)                          # (T, NA, F)
                    o_j = fo.reshape(-1, nA, E_, fo.shape[-1]).swapaxes(1, 2)                         # (T, E, nA, F)
                    a_j = traj_batch.action.reshape(-1, nA, E_).swapaxes(1, 2).astype(jnp.int32)     # (T, E, nA)
                    s_g = o_j.reshape(o_j.shape[:2] + (-1,))                                         # (T, E, nA F)
                    if _RB == "dr":  # D_i = r - E_{c~pi_i} R(s, <c, a^-i>)
                        rm_team = lambda p: reward_net.apply(p, s_g, a_j)
                        rm_loss = lambda p: (jnp.square(rm_team(p) - r_team) * nt).sum() / n_nt
                        r2 = 1.0 - rm_loss(rm_state.params) / jnp.maximum(sst, 1e-8)
                        beta = jnp.float32(1.0)
                        probs = traj_batch.info["pi_p"].reshape(-1, nA, E_, nAct).swapaxes(1, 2)       # (T, E, nA, A)
                        r_cf = jax.lax.map(lambda z: reward_net.apply(rm_state.params, *z, method=BaseJointRewardNet.counterfactual), (s_g, a_j))
                        dh = (r_team[..., None] - (probs * r_cf).sum(-1)).swapaxes(1, 2)              # (T, nA, E)
                        r_i = r_team[:, None] + beta * (dh - r_team[:, None])
                    elif _RB == "lidr":  # r_i = r + D_i, D_i = R(s, o_i, a_i) - max_a R(s, o_i, a)
                        if config.get("LEAN"):
                            # state instead of once per agent (LBF N = 32: the repeated input takes 29 GB)
                            def lidr_q(p):
                                d = [p["params"][f"Dense_{i}"] for i in range(3)]
                                k, S_ = d[0]["kernel"], s_g.shape[-1]
                                h = nn.relu((s_g @ k[:S_])[:, :, None] + o_j @ k[S_:] + d[0]["bias"])
                                h = nn.relu(h @ d[1]["kernel"] + d[1]["bias"])
                                return h @ d[2]["kernel"] + d[2]["bias"]
                        else:
                            xl = jnp.concatenate([jnp.broadcast_to(s_g[:, :, None], o_j.shape[:3] + (s_g.shape[-1],)), o_j], -1)  # (T, E, nA, .)
                            lidr_q = lambda p: reward_net.apply(p, xl)
                        taken = lambda q: jnp.take_along_axis(q, a_j[..., None], -1)[..., 0]               # (T, E, nA)
                        rm_team = lambda p: taken(lidr_q(p)).mean(-1)
                        rm_loss = lambda p: (jnp.square(taken(lidr_q(p)) - r_team[..., None]) * nt[..., None]).sum() / (n_nt * nA)
                        r2 = 1.0 - rm_loss(rm_state.params) / jnp.maximum(sst, 1e-8)
                        beta = jnp.float32(1.0)
                        q = lidr_q(rm_state.params)
                        dh = (taken(q) - q.max(-1)).swapaxes(1, 2)                                     # <= 0, (T, nA, E)
                        r_i = r_team[:, None] + beta * dh
                    else:
                        o_s = o_j.transpose(1, 2, 0, 3)                                                   # (E, nA, T, F)
                        a_s = a_j.transpose(1, 2, 0)                                                      # (E, nA, T)
                        pos_s, tm_s = episode_pos_mask(traj_batch.global_done.reshape(-1, nA, E_)[:, 0], config["NUM_STEPS"])
                        rng, _rs = jax.random.split(rng)
                        stas_eval = lambda prm: reward_net.apply(prm, o_s, a_s, pos_s, tm_s, train=False, rngs={"coalition": _rs})
                        rm_team = lambda p: stas_eval(p).sum(1).T
                        rm_loss = lambda p: (jnp.square(rm_team(p) - r_team) * nt).sum() / n_nt
                        r2 = 1.0 - rm_loss(rm_state.params) / jnp.maximum(sst, 1e-8)
                        beta = jnp.float32(1.0)
                        dh = stas_eval(rm_state.params).transpose(2, 1, 0)                                # (T, nA, E)
                        r_i = dh
                    dhat_cf = dh
                    r_i = jnp.where(nt[:, None] > 0, r_i, r_team[:, None])
                    r_train = r_i
                    traj_batch = traj_batch._replace(reward=r_i.reshape(traj_batch.reward.shape))
                    rm_diag = dict(diag_rm_r2=r2, diag_rm_beta=beta)
                else:
                    rm_pred = lambda p: reward_net.apply(p, x).reshape(-1, nA, E_) * rs
                    rm_team = lambda p: rm_pred(p).sum(1)
                    rm_loss = lambda p: (jnp.square(rm_pred(p).sum(1) - r_team) * nt).sum() / n_nt
                    r2 = 1.0 - rm_loss(rm_state.params) / jnp.maximum(sst, 1e-8)
                    beta = jnp.clip(r2, 0.0, 1.0) if config.get("RM_BETA") is None else jnp.float32(config["RM_BETA"])
                    if config.get("RM_HEADROOM") is not None:
                        ep_h = traj_batch.info["returned_episode"].astype(jnp.float32)
                        ret_h = traj_batch.info["returned_episode_returns"].astype(jnp.float32)
                        w_h = (ret_h * ep_h).sum() / jnp.maximum(ep_h.sum(), 1.0) / config["RM_HEADROOM_DIV"]
                        beta = beta * jnp.clip((1.0 - w_h) / config["RM_HEADROOM"], 0.0, 1.0)
                    if config.get("RM_TFRAC") is not None:  # second factor of beta (paper Eq. 5), key absent by default: 1 until fraction U0 of
                        # the updates, then linear in the fraction done before this update (2/U at the last update, 0 at the end of training)
                        u_frac = jnp.asarray(update_steps, jnp.float32) / config["NUM_UPDATES"]
                        beta = beta * jnp.clip((1.0 - u_frac) / (1.0 - config["RM_TFRAC"]), 0.0, 1.0)
                    dh = rm_pred(rm_state.params)
                    x_noop = jnp.concatenate([traj_batch.obs, jax.nn.one_hot(jnp.zeros_like(traj_batch.action), config["N_ACTIONS"])], -1)
                    dhat_cf = dh - reward_net.apply(rm_state.params, x_noop).reshape(-1, nA, E_) * rs  # additive model: own term only
                    if config.get("RM_ACTCENTER", False) or config.get("RM_STATEONLY", False) or config.get("RM_PBSTATE", False):

                        nAct = config["N_ACTIONS"]
                        pi_c = traj_batch.info["pi_p"].reshape(-1, nA, E_, nAct)
                        d_allc = jnp.stack([reward_net.apply(rm_state.params, jnp.concatenate(
                            [traj_batch.obs, jax.nn.one_hot(jnp.full_like(traj_batch.action, k_), nAct)], -1)).reshape(-1, nA, E_) * rs
                            for k_ in range(nAct)], -1)
                        phi_t = (pi_c * d_allc).sum(-1)
                        if config.get("RM_STATEONLY", False):
                            dh = phi_t
                        elif config.get("RM_PBSTATE", False):  # own-action part + state part as potential-based shaping (as in SMAX)
                            obs_T = batchify(last_obs, env.agents, config["NUM_ACTORS"])
                            _, pi_T = actor_network.apply(train_states[0].params, hstates[0], (obs_T[np.newaxis, :], last_done[np.newaxis, :]))
                            p_T = pi_T.probs.reshape(nA, E_, nAct)
                            dT_all = jnp.stack([reward_net.apply(rm_state.params, jnp.concatenate(
                                [obs_T, jax.nn.one_hot(jnp.full((obs_T.shape[0],), k_), nAct)], -1)).reshape(nA, E_) * rs
                                for k_ in range(nAct)], -1)
                            phi_T = (p_T * dT_all).sum(-1)
                            phi_next = jnp.concatenate([phi_t[1:], phi_T[None]], 0)
                            # no potential after the episode ends (global_done, as in GAE) or after the agent is done (its done at t + 1)
                            dn_next = jnp.concatenate([traj_batch.done[1:], last_done[None]], 0).reshape(-1, nA, E_)
                            cont = (1.0 - traj_batch.global_done.reshape(-1, nA, E_)) * (1.0 - dn_next)
                            dh = (dh - phi_t) + config["GAMMA"] * cont * phi_next - phi_t
                        else:
                            dh = dh - phi_t
                    r_i = r_team[:, None] + beta * (nA * dh - dh.sum(1, keepdims=True))   # mean over agents == team reward
                    if config.get("RM_REPLACE", False):
                        r_i = (1.0 - beta) * r_team[:, None] + beta * nA * dh
                    if config.get("RM_KEEPTEAM", False):
                        r_i = r_team[:, None] + beta * (nA - 1) * dh
                    r_i = jnp.where(nt[:, None] > 0, r_i, r_team[:, None])
                    if config.get("CF_EVENT_GATE", False):  # ablation: same zero-reward gate as for counterfactual credit
                        r_i = jnp.where(jnp.abs(r_team[:, None]) > 1e-8, r_i, r_team[:, None])
                    r_train = r_i
                    traj_batch = traj_batch._replace(reward=r_i.reshape(traj_batch.reward.shape))
                    rm_diag = dict(diag_rm_r2=r2, diag_rm_beta=beta)
                if config.get("RM_DEBUG", False):  # temporary: dead-ReLU check on the reward model
                    _, inter = reward_net.apply(rm_state.params, x[:, :512], capture_intermediates=True, mutable=["intermediates"])
                    it = inter["intermediates"]; ks = sorted(k for k in it if k.startswith("LayerNorm_")) or ["Dense_0", "Dense_1"]
                    pre = [it[k]["__call__"][0] for k in ks]
                    dead = [jnp.mean(jnp.all(z.reshape(-1, z.shape[-1]) <= 0, axis=0)) for z in pre]
                    jax.debug.print("r2 {r2:.3f} dead0 {d0:.2f} dead1 {d1:.2f} dh_std {ds:.2e} rs {rs:.2e}", r2=r2, d0=dead[0], d1=dead[1], ds=dh.std(), rs=jnp.sqrt(sst))
                if "cf_d" in traj_batch.info:  # learned credit vs simulator counterfactual (one agent's action changed, others fixed)
                    cd = traj_batch.info["cf_d"].reshape(-1, nA, E_)
                    cc = lambda a, b: jnp.mean((a - a.mean()) * (b - b.mean())) / jnp.sqrt(a.var() * b.var() + 1e-12)
                    nz = jnp.abs(cd) > 1e-6
                    mnz = lambda z: (z * nz).sum() / jnp.maximum(nz.sum(), 1.0)
                    rm_diag["diag_cf_corr"] = cc(dhat_cf, cd)
                    rm_diag["diag_cf_sign_acc_nz"] = mnz((jnp.sign(dhat_cf) == jnp.sign(cd)).astype(jnp.float32))  # on steps where it mattered
                    rm_diag["diag_cf_frac_nz"] = nz.mean()
                    zz = 1.0 - nz
                    mag = mnz(jnp.abs(cd))
                    rm_diag["diag_cf_relmag_err_nz"] = mnz(jnp.abs(dhat_cf - cd)) / jnp.maximum(mag, 1e-9)  # magnitude error where the action mattered
                    rm_diag["diag_cf_false_rate_z"] = (zz * (jnp.abs(dhat_cf) > 0.25 * mag)).sum() / jnp.maximum(zz.sum(), 1.0)  # signal where it did not
                    rm_diag["diag_cf_pos_frac_nz"] = mnz((cd > 0).astype(jnp.float32))  # sign accuracy of an always-positive baseline
                    # the reward actually trained on (incl. fallbacks), agent-specific part only: the common part acts like the team reward
                    spec = lambda z: z - z.mean(1, keepdims=True)
                    st_, sc_ = spec(r_train), spec(cd)
                    rm_diag["diag_tr_spec_corr"] = cc(st_, sc_)
                    z0 = jnp.abs(r_team) < 1e-8  # event-gate condition: on zero-team-reward steps no single-agent change alters the reward
                    rm_diag["diag_gate_exc"] = (nz.any(1) & z0).sum() / jnp.maximum(z0.sum(), 1)
                    rm_diag["diag_tr_mass_z"] = (jnp.abs(st_) * zz).sum() / jnp.maximum((jnp.abs(st_) * nz).sum(), 1e-12)  # spurious / real mass
                    # the L1 mass ratio above is not 0 for exact credit: subtracting the agent mean puts -c/N on zero-effect agents
                    # at effect steps. Its value for the exact credit itself:
                    rm_diag["diag_tr_mass_z_exact"] = (jnp.abs(sc_) * zz).sum() / jnp.maximum((jnp.abs(sc_) * nz).sum(), 1e-12)
                    # doses in the units of the error-injection experiment (r = squared error / squared exact credit), on the
                    # agent-specific parts. The trained credit is first scaled to the exact credit by least squares on reward steps
                    # (PPO normalizes advantages, so its overall scale is free). Spurious dose: scaled credit on zero-reward steps,
                    # where the exact credit is zero for every agent (gate condition); magnitude dose: error on reward steps
                    # (= 1 - uncentred correlation^2 there).
                    ev, zr = (~z0)[:, None, :], z0[:, None, :]
                    a_sc = (st_ * sc_ * ev).sum() / jnp.maximum((jnp.square(st_) * ev).sum(), 1e-12)
                    den = jnp.maximum((jnp.square(sc_) * ev).sum(), 1e-12)
                    rm_diag["diag_dose_spur"] = jnp.square(a_sc) * (jnp.square(st_) * zr).sum() / den
                    rm_diag["diag_dose_mag"] = (jnp.square(a_sc * st_ - sc_) * ev).sum() / den
                    rm_diag["diag_dose_scale"] = a_sc
                    # the same scaled error split as in the injection experiment: zero-effect agent-steps (exact credit 0 for that
                    # agent, including bystanders at reward steps) vs effect agent-steps, over the total squared exact credit
                    e_sc, den_all = a_sc * st_ - sc_, jnp.maximum(jnp.square(sc_).sum(), 1e-12)
                    rm_diag["diag_dose_spur_ag"] = (jnp.square(e_sc) * zz).sum() / den_all
                    rm_diag["diag_dose_mag_ag"] = (jnp.square(e_sc) * nz).sum() / den_all
                    rm_diag["diag_tr_e2_zr"] = (jnp.square(st_) * zr).sum() / jnp.maximum((jnp.square(st_) * ev).sum(), 1e-12)  # unscaled
                    if config.get("CF_DIAG_COND", False):
                        # agent-steps (zz). Proposition 1's direction term E[s_i e_i] sees only the part of E[e_i | x, a_i] that varies
                        # with a_i. As a function of agent i's own action the trained agent-specific credit is beta (N-1) d(o_i, a_i) +
                        # terms free of a_i (others' d_j, the state), and the exact own credit is non-zero only for LOAD (cf_dload).
                        # Own-action part, centred under the policy: g = a_sc beta (N-1) (d(a_i) - sum_a pi(a) d(a))
                        #   - (1 - 1/N) (c_i(a_i) - pi(LOAD) c_i(LOAD)); the rest of e_sc (f) does not depend on a_i.
                        nAct = config["N_ACTIONS"]
                        pi_p = traj_batch.info["pi_p"].reshape(-1, nA, E_, nAct)
                        dl = traj_batch.info["cf_dload"].reshape(-1, nA, E_)
                        act_ = traj_batch.action.reshape(-1, nA, E_)
                        d_all = jnp.stack([reward_net.apply(rm_state.params, jnp.concatenate(
                            [traj_batch.obs, jax.nn.one_hot(jnp.full_like(traj_batch.action, k_), nAct)], -1)).reshape(-1, nA, E_) * rs
                            for k_ in range(nAct)], -1)
                        d_act = jnp.take_along_axis(d_all, act_[..., None], -1)[..., 0]
                        g_l = a_sc * beta * (nA - 1) * (d_act - (pi_p * d_all).sum(-1)) * nt[:, None, :]
                        c_own = (act_ == 5) * dl  # exact own credit of the action taken (equals cd)
                        g_e = (1.0 - 1.0 / nA) * (c_own - pi_p[..., 5] * dl)
                        g_ = g_l - g_e
                        nzz = jnp.maximum(zz.sum(), 1.0)
                        ref_s = (jnp.abs(sc_) * nz).sum() / jnp.maximum(nz.sum(), 1.0)  # mean |exact agent-specific credit| on effect steps
                        rm_diag["diag_cond_e2"] = (jnp.square(e_sc) * zz).sum() / den_all  # = diag_dose_spur_ag
                        rm_diag["diag_cond_g2"] = (jnp.square(g_) * zz).sum() / den_all  # own-action (direction) part
                        rm_diag["diag_cond_gl2"] = (jnp.square(g_l) * zz).sum() / den_all  # learned side only
                        rm_diag["diag_cond_f2"] = (jnp.square(e_sc - g_) * zz).sum() / den_all  # part free of a_i
                        rm_diag["diag_cond_mean"] = (e_sc * zz).sum() / nzz / jnp.maximum(ref_s, 1e-12)
                        em = (e_sc * zz).sum() / nzz
                        ss_b = 0.0
                        for k_ in range(nAct):
                            zk = zz * (act_ == k_)
                            nk = zk.sum()
                            mk = (e_sc * zk).sum() / jnp.maximum(nk, 1.0)
                            ss_b = ss_b + nk * jnp.square(mk - em)
                            rm_diag[f"diag_cond_ma{k_}"] = mk / jnp.maximum(ref_s, 1e-12)  # E[e_sc | zero effect, a_i = k] / ref
                            rm_diag[f"diag_cond_ga{k_}"] = (g_ * zk).sum() / jnp.maximum(nk, 1.0) / jnp.maximum(ref_s, 1e-12)
                            rm_diag[f"diag_cond_na{k_}"] = nk / nzz
                        rm_diag["diag_cond_eta2"] = ss_b / jnp.maximum((jnp.square(e_sc - em) * zz).sum(), 1e-12)  # between-action share
                        # fully null agent-steps: no action of agent i (LOAD included) would change this step's reward, so the exact
                        # credit is 0 for every action and the whole error, and its own-action part g_l, is spurious credit
                        nn_ = zz * (jnp.abs(dl) <= 1e-6)
                        nnn = jnp.maximum(nn_.sum(), 1.0)
                        rm_diag["diag_cond_null_frac"] = nn_.sum() / nzz
                        rm_diag["diag_cond_null_e2"] = (jnp.square(e_sc) * nn_).sum() / den_all
                        rm_diag["diag_cond_null_g2"] = (jnp.square(g_l) * nn_).sum() / den_all
                        rm_diag["diag_cond_null_mean"] = (e_sc * nn_).sum() / nnn / jnp.maximum(ref_s, 1e-12)
                        for k_ in range(nAct):
                            zk = nn_ * (act_ == k_)
                            rm_diag[f"diag_cond_null_ma{k_}"] = (e_sc * zk).sum() / jnp.maximum(zk.sum(), 1.0) / jnp.maximum(ref_s, 1e-12)
                            rm_diag[f"diag_cond_null_ga{k_}"] = (g_l * zk).sum() / jnp.maximum(zk.sum(), 1.0) / jnp.maximum(ref_s, 1e-12)
                        rm_diag["diag_cond_chk"] = jnp.abs(cd - c_own).max() / jnp.maximum(ref_s, 1e-12)  # 0 if only LOAD has effects
                        rm_diag["diag_cond_dchk"] = jnp.abs(d_act - dh).max() / jnp.maximum(jnp.abs(dh).max(), 1e-12)  # 0: same d as trained
                if "oracle_d" in traj_batch.info:  # correlation of the learned split with the exact one (non-terminal steps)
                    od, m = traj_batch.info["oracle_d"].reshape(-1, nA, E_), jnp.broadcast_to(nt[:, None], dh.shape)
                    mu = lambda z: (z * m).sum() / jnp.maximum(m.sum(), 1.0)
                    rm_diag["diag_rm_corr"] = mu((dh - mu(dh)) * (od - mu(od))) / jnp.sqrt(
                        mu(jnp.square(dh - mu(dh))) * mu(jnp.square(od - mu(od))) + 1e-12)

                # RM_NORM: optimize the MSE divided by the batch reward variance; with tiny rewards (LBF, mean ~3e-4)
                # raw MSE gradients sit at Adam's epsilon and the model never leaves d = 0. R^2 above is unchanged.
                rm_obj = (lambda p: rm_loss(p) / jnp.maximum(sst, 1e-12)) if (config.get("RM_NORM", False) or config.get("RM_TNORM", False)) else rm_loss

                rm_state0 = rm_state
                if config.get("RM_ES", False) and (True):  # early stopping: fit on 80% of envs, keep the step with the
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
                elif config.get("RM_BASE") == "stas":  # official STAS fit: train mode (dropout), fresh coalitions and a random
                    # minibatch of RM_STAS_MB environments every step (official: minibatches of 256 trajectories of 25 steps)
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
                if config.get("RM_SKIP_EMPTY", False):  # opt-in (off in every paper run): a batch whose team reward has zero
                    # variance (sparse rewards, no event at all) leaves the reward model and its Adam state unchanged; otherwise the
                    # normalized objective divides by the 1e-12 floor and the huge gradients inflate Adam's second moment
                    rm_state = jax.tree.map(lambda a_, b_: jnp.where(sst > 1e-12, a_, b_), rm_state, rm_state0)
                if config["ENV_NAME"] == "rware":  # batches without any delivery, and the size of this reward-model update
                    rm_diag["diag_rm_zero"] = (sst <= 1e-12).astype(jnp.float32)
                    rm_diag["diag_rm_dparam"] = optax.global_norm(jax.tree.map(lambda a_, b_: a_ - b_, rm_state.params, rm_state0.params))

            if PRD:
                # PRD-MAPPO-shared relabel from Q's attention at rollout time (as in runs/smax/mappo_fed.py): the team
                # reward is split in proportion to the mean attention the other agents pay to j (Sec. 3.3); soft
                # relevance (Sec. 3.2): agent i's reward is its share plus sum_{j != i} w_ji share_j.
                nA, E_ = env.num_agents, config["NUM_ENVS"]
                r_cols = traj_batch.reward                                            # team reward in every column (T, NA)
                r_team = r_cols.reshape(-1, nA, E_)[:, 0]                              # (T, E)
                W4 = traj_batch.attn.reshape(-1, nA, E_, nA)                           # W4[t, i, e, j] = w_ij (i attends to j)
                Wt = W4.sum(1) / (nA - 1)                                              # (T, E, N): mean attention paid to j
                frac = Wt / jnp.maximum(Wt.sum(-1, keepdims=True), 1e-8)
                share = r_team[..., None] * frac                                       # sums to the team reward
                coef = frac + jnp.einsum("tjei,tej->tei", W4, frac)
                if config.get("PRD_SCALE", False):
                    # unscaled weights sum to about 2, so each agent got about 2/N of the team reward; the authors' code multiplies by N)
                    coef = coef * nA / jnp.maximum(coef.sum(-1, keepdims=True), 1e-8)
                if config.get("PRD_SPLIT", "reward") == "return":  # split the shared lambda-return at s_t (below)
                    coef_cols = coef.transpose(0, 2, 1).reshape(r_cols.shape)
                elif config.get("PRD_SPLIT", "reward") == "reward":  # split each step's team reward with that step's weights, then per-agent GAE
                    traj_batch = traj_batch._replace(reward=(r_team[..., None] * coef).transpose(0, 2, 1).reshape(r_cols.shape))
                # diagnostics: agreement of the share with the exact split (individual rewards / N); within a step only
                # reward steps contribute. Attention entropy relative to uniform over the N-1 teammates.
                od = traj_batch.info["oracle_d"].reshape(-1, nA, E_).transpose(0, 2, 1)  # (T, E, N)
                cw = lambda z: z - z.mean(-1, keepdims=True)
                sw, ow = cw(share), cw(od)
                prd_diag = dict(
                    diag_prd_corr_within=(sw * ow).sum() / jnp.sqrt((sw * sw).sum() * (ow * ow).sum() + 1e-12),
                    diag_prd_attn_ent=-(W4 * jnp.log(jnp.maximum(W4, 1e-12))).sum(-1).mean() / jnp.log(nA - 1.0),
                    diag_prd_frac_max=frac.max(-1).mean())

            last_world_state = last_obs["world_state"].swapaxes(0,1)
            last_world_state = last_world_state.reshape((config["NUM_ACTORS"],-1))
            cr_in = (
                (obs_dft(batchify(last_obs, env.agents, config["NUM_ACTORS"])[None], env.num_agents), None) if CIRC else last_world_state[None, :],
                last_done[np.newaxis, :],
            )
            if PRD:  # Q's lambda-return needs a joint action at s_T for its bootstrap: sample it from the current actor
                obs_T = batchify(last_obs, env.agents, config["NUM_ACTORS"])
                _, pi_T = actor_network.apply(train_states[0].params, hstates[0], (obs_T[None], last_done[None]))
                rng, _rq = jax.random.split(rng)
                _, last_val, _, q_T, _ = critic_network.apply(train_states[1].params, hstates[1], cr_in + (pi_T.sample(seed=_rq), obs_T[None]))
                q_T = q_T.squeeze()
            elif GPAE:  # the bootstrap needs a joint action and the policy at s_T: sample them from the current actor (as SMAX)
                obs_T = batchify(last_obs, env.agents, config["NUM_ACTORS"])
                _, pi_T = actor_network.apply(train_states[0].params, hstates[0], (obs_T[None], last_done[None]))
                rng, _rq = jax.random.split(rng)
                _, last_val = critic_network.apply(train_states[1].params, hstates[1], cr_in + (pi_T.sample(seed=_rq), pi_T.probs))
            else:
                _, last_val = critic_network.apply(train_states[1].params, hstates[1], cr_in)
            last_val = last_val.squeeze()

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
            if PRD:  # per-agent GAE with b_i(s, a^{-i}) as the value at every step, bootstrapped with V(s_T) (CREDIT=td in SMAX)
                adv_b, tgt_b = _calculate_gae(traj_batch._replace(value=traj_batch.bvalue), last_val)
                _, tgt_q = _calculate_gae(traj_batch._replace(value=traj_batch.qvalue, reward=r_cols), q_T)  # Q: team lambda-return, SARSA(lambda)
                advantages, targets = adv_b, jnp.stack([targets, tgt_b, tgt_q], -1)
                prd_diag["diag_prd_q_ev"] = 1.0 - jnp.var(tgt_q - traj_batch.qvalue) / jnp.maximum(jnp.var(tgt_q), 1e-8)
                if config.get("PRD_SPLIT", "reward") == "return":  # per-agent return = weight(s_t) x team lambda-return
                    y_ = coef_cols * tgt_q
                    advantages, targets = y_ - traj_batch.bvalue, jnp.stack([y_, y_, tgt_q], -1)

            # UPDATE NETWORK
            def _update_epoch(update_state, unused):
                def _update_minbatch(train_states, batch_info):
                    actor_train_state, critic_train_state = train_states
                    if config.get("LEAN"):
                        batch_info, cols = batch_info
                    ac_init_hstate, cr_init_hstate, traj_batch, advantages, targets = batch_info
                    if config.get("LEAN"):
                        if CIRC and (PRD or GPAE):  # whole envs: only their observations
                            ws_ = (X_obs[:, :, cols[:config["NUM_ENVS"] // config["NUM_MINIBATCHES"]]], None)
                        else:
                            ws_ = (X_obs, cols) if CIRC else _lean_world_state(obs_all, cols)
                        traj_batch = traj_batch._replace(world_state=ws_)

                    def _actor_loss_fn(actor_params, init_hstate, traj_batch, gae):
                        # RERUN NETWORK
                        _, pi = actor_network.apply(
                            actor_params,
                            init_hstate.squeeze(),
                            (traj_batch.obs, traj_batch.done),
                        )
                        log_prob = pi.log_prob(traj_batch.action)

                        # CALCULATE ACTOR LOSS
                        logratio = log_prob - traj_batch.log_prob
                        ratio = jnp.exp(logratio)
                        gae = (gae - gae.mean()) / (gae.std() + 1e-8)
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
                        loss_actor = loss_actor.mean()
                        entropy = pi.entropy().mean()
                        
                        # debug
                        approx_kl = ((ratio - 1) - logratio).mean()
                        clip_frac = jnp.mean(jnp.abs(ratio - 1) > config["CLIP_EPS"])
                        
                        actor_loss = (
                            loss_actor
                            - config["ENT_COEF"] * entropy
                        )
                        return actor_loss, (loss_actor, entropy, ratio, approx_kl, clip_frac)
                    
                    def _critic_loss_fn(critic_params, init_hstate, traj_batch, targets):
                        if PRD:  # V, b and Q heads, each with the same clipped value loss
                            _, value, bpred, qpred, _ = critic_network.apply(
                                critic_params, init_hstate.squeeze(), (traj_batch.world_state, traj_batch.done, traj_batch.action, traj_batch.obs))

                            def vloss(pred, old, tgt):
                                clipped = old + (pred - old).clip(-config["CLIP_EPS"], config["CLIP_EPS"])
                                return 0.5 * jnp.maximum(jnp.square(pred - tgt), jnp.square(clipped - tgt)).mean()
                            value_loss = (vloss(value, traj_batch.value, targets[..., 0]) + vloss(bpred, traj_batch.bvalue, targets[..., 1])
                                          + vloss(qpred, traj_batch.qvalue, targets[..., 2]))
                            return config["VF_COEF"] * value_loss, (value_loss)
                        # RERUN NETWORK
                        _, value = critic_network.apply(critic_params, init_hstate.squeeze(), (traj_batch.world_state,  traj_batch.done)
                                                        + ((traj_batch.action, traj_batch.info["pi_p"]) if GPAE else ()))

                        # CALCULATE VALUE LOSS
                        value_pred_clipped = traj_batch.value + (
                            value - traj_batch.value
                        ).clip(-config["CLIP_EPS"], config["CLIP_EPS"])
                        value_losses = jnp.square(value - targets)
                        value_losses_clipped = jnp.square(value_pred_clipped - targets)
                        value_loss = (
                            0.5 * jnp.maximum(value_losses, value_losses_clipped).mean()
                        )
                        critic_loss = config["VF_COEF"] * value_loss
                        return critic_loss, (value_loss)

                    actor_grad_fn = jax.value_and_grad(_actor_loss_fn, has_aux=True)
                    actor_loss, actor_grads = actor_grad_fn(
                        actor_train_state.params, ac_init_hstate, traj_batch, advantages
                    )
                    critic_grad_fn = jax.value_and_grad(_critic_loss_fn, has_aux=True)
                    critic_loss, critic_grads = critic_grad_fn(
                        critic_train_state.params, cr_init_hstate, traj_batch, targets
                    )
                    
                    actor_train_state = actor_train_state.apply_gradients(grads=actor_grads)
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
                obs_all = traj_batch.obs  # (T, NUM_ACTORS, F), agent-major columns; used by --lean only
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
                if PRD or GPAE:  # shuffle whole envs: each minibatch keeps every agent of its envs, agent-major (joint-action reshape)
                    E_, M_ = config["NUM_ENVS"], config["NUM_MINIBATCHES"]
                    pe = jax.random.permutation(_rng, E_).reshape(M_, 1, E_ // M_)
                    permutation = (jnp.arange(env.num_agents)[None, :, None] * E_ + pe).reshape(-1)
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

                if config.get("LEAN"):
                    minibatches = (minibatches, permutation.reshape(config["NUM_MINIBATCHES"], -1))
                train_states, loss_info = jax.lax.scan(
                    _update_minbatch, train_states, minibatches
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

            update_state = (
                train_states,
                initial_hstates,
                traj_batch,
                advantages,
                targets,
                rng,
            )
            update_state, loss_info = jax.lax.scan(
                _update_epoch, update_state, None, config["UPDATE_EPOCHS"]
            )
            loss_info["ratio_0"] = loss_info["ratio"].at[0,0].get()
            loss_info = jax.tree.map(lambda x: x.mean(), loss_info)
            
            train_states = update_state[0]
            nA, nE = env.num_agents, config["NUM_ENVS"]
            ep = traj_batch.info["returned_episode"].reshape(config["NUM_STEPS"], nA, nE)[:, 0]
            ret = traj_batch.info["returned_episode_returns"].reshape(config["NUM_STEPS"], nA, nE)[:, 0]
            A3 = advantages.reshape(-1, nA, nE)
            icc = 1.0 - jnp.square(A3 - A3.mean(1, keepdims=True)).sum() / jnp.maximum(jnp.square(A3 - A3.mean()).sum(), 1e-8)
            metric = {"returns": (ret * ep).sum() / jnp.maximum(ep.sum(), 1), "diag_adv_icc": icc,
                      "diag_ent": loss_info["entropy"], "diag_kl": loss_info["approx_kl"]}
            if LRD:
                metric.update(rm_diag)
            if config["ENV_NAME"] == "rware":  # log-wrapper info is env-major (col = env * N + agent); each agent's logged return is
                # N x its own delivery return, so the agent mean is the team's delivery count per episode (exact, all envs)
                T_, TL_ = config["NUM_STEPS"], config["ENV_KWARGS"].get("time_limit", 500)
                ep_e = traj_batch.info["returned_episode"].reshape(T_, nE, nA)[..., 0]
                ret_e = traj_batch.info["returned_episode_returns"].reshape(T_, nE, nA).mean(-1)
                len_e = traj_batch.info["returned_episode_lengths"].reshape(T_, nE, nA)[..., 0]
                n_ep = jnp.maximum(ep_e.sum(), 1)
                metric.update(team_returns=(ret_e * ep_e).sum() / n_ep, ep_count=ep_e.sum().astype(jnp.float32),
                              diag_ep_len=(len_e * ep_e).sum() / n_ep, diag_coll_frac=((len_e < TL_) * ep_e).sum() / n_ep,
                              # deliveries per 500 env-steps over the whole batch (does not depend on episode ends)
                              diag_deliv500=500.0 * traj_batch.info["oracle_d"].sum() * nA
                              / (config["ENV_KWARGS"].get("reward_scale", 1.0) * T_ * nE))
            if PRD:
                metric.update(prd_diag)
            if "inj_e2" in traj_batch.info:  # realised size of the injected credit error (batch totals)
                si = {k: traj_batch.info[k].sum() for k in ("inj_e2", "inj_d2", "inj_e1", "inj_d1", "inj_fp", "inj_z")}
                metric.update(diag_inj_rel2=si["inj_e2"] / jnp.maximum(si["inj_d2"], 1e-12),
                              diag_inj_rel1=si["inj_e1"] / jnp.maximum(si["inj_d1"], 1e-12),
                              diag_inj_fp_rate=si["inj_fp"] / jnp.maximum(si["inj_z"], 1.0),
                              diag_inj_frac_nz=1.0 - si["inj_z"] / traj_batch.info["inj_z"].size)
            if "inj_elig" in traj_batch.info:
                ie = {k: traj_batch.info[k] for k in ("inj_elig", "inj_es", "inj_fp", "inj_z", "inj_d1", "inj_pcap", "inj_sel")}
                ref_ = ie["inj_d1"].sum() / jnp.maximum((1.0 - ie["inj_z"]).sum(), 1.0)  # mean |exact credit| on effect agent-steps
                metric.update(diag_inj_elig_frac=ie["inj_elig"].sum() / jnp.maximum(ie["inj_z"].sum(), 1.0),  # eligible / zero-effect
                              diag_inj_p_elig=ie["inj_fp"].sum() / jnp.maximum(ie["inj_elig"].sum(), 1.0),  # realised rate among eligible
                              diag_inj_pcap=ie["inj_pcap"].mean(),  # share of steps where the rate hit 1 (size below target)
                              diag_inj_sel_frac=ie["inj_sel"].mean(),  # share of all agent-steps whose action is in the subset
                              # conditional mean error on eligible zero-effect steps and on the other zero-effect steps, / ref
                              diag_inj_bias_elig=(ie["inj_es"] * ie["inj_elig"]).sum() / jnp.maximum(ie["inj_elig"].sum(), 1.0) / jnp.maximum(ref_, 1e-12),
                              diag_inj_bias_other=(ie["inj_es"] * (ie["inj_z"] - ie["inj_elig"])).sum()
                              / jnp.maximum((ie["inj_z"] - ie["inj_elig"]).sum(), 1.0) / jnp.maximum(ref_, 1e-12))
            rng = update_state[-1]
            update_steps = update_steps + 1
            if LRD:
                train_states = train_states + (rm_state,)
            runner_state = (train_states, env_state, last_obs, last_done, hstates, rng)
            return (runner_state, update_steps), metric

        rng, _rng = jax.random.split(rng)
        runner_state = (
            (actor_train_state, critic_train_state) + ((rm_train_state,) if LRD else ()),
            env_state,
            obsv,
            jnp.zeros((config["NUM_ACTORS"]), dtype=bool),
            (ac_init_hstate, cr_init_hstate),
            _rng,
        )
        ck_at = config.get("CKPT_UPDATES")
        if not ck_at:
            runner_state, metric = jax.lax.scan(
                _update_step, (runner_state, 0), None, config["NUM_UPDATES"]
            )
            return {"metric": metric}
        carry, mets, cks, u0 = (runner_state, 0), [], [], 0
        for u in ck_at:  # the same update sequence split into segments; params saved at each segment end
            carry, m_ = jax.lax.scan(_update_step, carry, None, u - u0)
            mets.append(m_)
            cks.append({"actor": carry[0][0][0].params, "critic": carry[0][0][1].params})
            u0 = u
        if u0 < int(config["NUM_UPDATES"]):
            carry, m_ = jax.lax.scan(_update_step, carry, None, int(config["NUM_UPDATES"]) - u0)
            mets.append(m_)
        return {"metric": jax.tree.map(lambda *x: jnp.concatenate(x), *mets), "ckpts": jax.tree.map(lambda *x: jnp.stack(x), *cks)}

    return train

@hydra.main(version_base=None, config_path="config", config_name="mappo_homogenous_rnn_mpe")
def main(config):

    config = OmegaConf.to_container(config)
    wandb.init(
        entity=config["ENTITY"],
        project=config["PROJECT"],
        tags=["MAPPO", "RNN", config["ENV_NAME"]],
        config=config,
        mode=config["WANDB_MODE"],
    )
    rng = jax.random.PRNGKey(config["SEED"])
    with jax.disable_jit(False):
        train_jit = jax.jit(make_train(config)) 
        out = train_jit(rng)

    
if __name__=="__main__":
    main()