"""JAX port of the official STAS reward model (Chen et al., AAAI 2024; github.com/zowiezhang/stas, commit 6312725,
models/reward_model/mard/{mard.py,modules.py}, class STAS = reward_model_version v1, configs/STAS_MPE.py defaults).

Kept from the official code: state Linear + action Embedding(n_actions + 1) + position Embedding; n_layers EncoderLayer
blocks over time per agent (post-LN exactly as modules.EncoderLayer, including its residual pattern
out = LN2(FFN(LN1(x + att)) + att + att), GELU feed-forward of width emb, LayerNorm eps 1e-12, causal mask);
ShapelyAttention over agents (agent-ID embedding of a random permutation of the agents, sample_num Bernoulli(0.5)
coalition masks with the diagonal kept, one mask shared by the batch, agent-specific query projections, shared key and
value, output = mean over the sampled coalitions, no residual or LayerNorm); Linear(emb, 1) per agent and step;
dropout 0.5 everywhere in training (the official STAS(..., dropout=0.3) leaves emb_dropout at its default 0.5), off when
the rewards are computed (model.eval()); Adam lr 5e-4 with L2 weight decay 1e-5.
Adapted to our setting: the targets are the per-step team rewards (our environments reward every step), so the loss is
MSE between sum_i phi_i(t) and r_t on non-terminal steps instead of between sum_{i,t} phi and the episodic return; the
time axis is the rollout, with attention only to earlier steps of the same episode and positions counted from the
episode start (or the rollout start for episodes that began in an earlier rollout).
"""
import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np

LN_EPS = 1e-12


def episode_pos_mask(done, max_len):
    """done (T, E): episode ended at step t. Returns positions (E, T) and the causal same-episode mask (E, T, T)."""
    T = done.shape[0]
    start = jnp.concatenate([jnp.ones_like(done[:1]), done[:-1]], 0).astype(jnp.int32)       # step t starts an episode
    ep = jnp.cumsum(start, 0)                                                                   # episode index (T, E)
    t_idx = jnp.arange(T)[:, None]
    last_start = jax.lax.cummax(jnp.where(start > 0, t_idx, 0), axis=0)
    pos = jnp.clip(t_idx - last_start, 0, max_len - 1).T                                      # (E, T)
    same = (ep.T[:, :, None] == ep.T[:, None, :]) & (jnp.arange(T)[None, :, None] >= jnp.arange(T)[None, None, :])
    return pos, same


def _tu(bound):  # torch.nn.Linear default init: weight and bias ~ U(-1/sqrt(fan_in), 1/sqrt(fan_in))
    return lambda key, shape, dtype=jnp.float32: jax.random.uniform(key, shape, dtype, -bound, bound)


class TDense(nn.Module):  # nn.Linear with torch's default initialization
    features: int

    @nn.compact
    def __call__(self, x):
        b = 1.0 / np.sqrt(x.shape[-1])
        w = self.param("kernel", _tu(b), (x.shape[-1], self.features))
        return x @ w + self.param("bias", _tu(b), (self.features,))


def TEmbed(num, features, name):  # nn.Embedding default init N(0, 1)
    return nn.Embed(num, features, embedding_init=nn.initializers.normal(1.0), name=name)


class _MHA(nn.Module):  # modules.MultiHeadAttention / MultiAgentAttention (agent_q: one query projection per agent)
    emb: int
    heads: int
    dropout: float
    n_agents: int = 0

    @nn.compact
    def __call__(self, x, mask, train):
        hd = self.emb // self.heads
        if self.n_agents:
            b = 1.0 / np.sqrt(self.emb)
            wq = self.param("W_Q_kernel", _tu(b), (self.n_agents, self.emb, self.emb))
            bq = self.param("W_Q_bias", _tu(b), (self.n_agents, self.emb))
            q = jnp.einsum("...nd,nde->...ne", x, wq) + bq
        else:
            q = TDense(self.emb, name="W_Q")(x)
        k, v = TDense(self.emb, name="W_K")(x), TDense(self.emb, name="W_V")(x)
        split = lambda z: z.reshape(z.shape[:-1] + (self.heads, hd)).swapaxes(-2, -3)          # (..., H, L, hd)
        s = split(q) @ split(k).swapaxes(-1, -2) / np.sqrt(hd)
        s = jnp.where(mask[..., None, :, :] == 0, -1e9, s)                                     # masked_fill(mask == 0, -1e9)
        p = nn.Dropout(self.dropout, deterministic=not train)(jax.nn.softmax(s, -1))
        c = (p @ split(v)).swapaxes(-2, -3)
        c = c.reshape(c.shape[:-2] + (self.emb,))
        return nn.Dropout(self.dropout, deterministic=not train)(TDense(self.emb, name="linear")(c))


class _EncoderLayer(nn.Module):  # modules.EncoderLayer (post-LN, its exact residual pattern)
    emb: int
    heads: int
    dropout: float

    @nn.compact
    def __call__(self, x, mask, train):
        att = _MHA(self.emb, self.heads, self.dropout, name="self_attn")(x, mask, train)
        h = nn.LayerNorm(epsilon=LN_EPS, name="layer_norm1")(x + att)
        f = TDense(self.emb, name="dense2")(jax.nn.gelu(TDense(self.emb, name="dense1")(h), approximate=False))
        f = nn.Dropout(self.dropout, deterministic=not train)(f) + att
        return nn.LayerNorm(epsilon=LN_EPS, name="layer_norm2")(f + att)


class STASOfficial(nn.Module):
    n_agents: int
    n_actions: int
    emb: int = 128
    heads: int = 4
    layers: int = 3
    sample_num: int = 5
    dropout: float = 0.5
    max_len: int = 128
    ep_len: int = 0
    # draws), about 1.5x faster: attention inside blocks of ep_len steps instead of over the whole rollout, and one_call
    one_call: bool = False  # all coalitions in one call (same function, other dropout draws); alone for rollouts with random episode ends

    @nn.compact
    def __call__(self, obs, act, pos, tmask, train=False, perm=None, cmasks=None):
        """obs (E, N, T, F), act (E, N, T) int, pos (E, T) int, tmask (E, T, T) -> per-agent rewards (E, N, T).
        perm (N,) and cmasks (S, N, N) override the random agent-ID permutation and coalition masks (tests only)."""
        E, N, T, _ = obs.shape
        x = (TDense(self.emb, name="state_emb")(obs) + TEmbed(self.n_actions + 1, self.emb, "action_emb")(act)
             + TEmbed(self.max_len, self.emb, "pos_embedding")(pos)[:, None])
        x = x.reshape(E * N, T, self.emb)
        L = self.ep_len
        if L:
            G = -(-(T + L - 1) // L)                                                         # blocks that cover T steps at any offset
            slot = jnp.arange(T) + (pos[0, -1] + 1 - T) % L                                  # block * L + step in episode, for each rollout step
            real = jnp.zeros(G * L, bool).at[slot].set(True).reshape(G, L)
            m = (jnp.tril(jnp.ones((L, L), bool)) & real[:, None] | jnp.eye(L, dtype=bool))[None]
            x = jnp.zeros((E * N, G * L, self.emb)).at[:, slot].set(x).reshape(E * N, G, L, self.emb)
        else:
            m = jnp.broadcast_to(tmask[:, None], (E, N, T, T)).reshape(E * N, T, T)
        for i in range(self.layers):
            x = _EncoderLayer(self.emb, self.heads, self.dropout, name=f"layers_{i}")(x, m, train)
        if L:
            x = x.reshape(E * N, G * L, self.emb)[:, slot]
        x = x.reshape(E, N, T, self.emb).transpose(0, 2, 1, 3).reshape(E * T, N, self.emb)
        # ShapelyAttention
        if perm is None:
            perm = jax.random.permutation(self.make_rng("coalition"), N)
        x = x + TEmbed(self.n_agents, self.emb, "agent_embedding")(perm)[None]
        if cmasks is None:
            b = jax.random.bernoulli(self.make_rng("coalition"), 0.5, (self.sample_num, N, N)).astype(jnp.float32)
            cmasks = b * (1.0 - jnp.eye(N)) + jnp.eye(N)
        phi = _MHA(self.emb, self.heads, self.dropout, n_agents=self.n_agents, name="phi")
        if L or self.one_call:
            out = phi(x, cmasks[:, None], train).mean(0)
        else:
            out = sum(phi(x, cmasks[s][None], train) for s in range(cmasks.shape[0])) / cmasks.shape[0]
        out = out.reshape(E, T, N, self.emb).transpose(0, 2, 1, 3)
        return TDense(1, name="linear")(out)[..., 0]
