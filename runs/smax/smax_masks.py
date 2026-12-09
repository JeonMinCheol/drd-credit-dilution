"""Observation transforms on SMAX unit_list observations (shared by training and analysis).

A condition is one or more parts joined by '+', e.g. "ally_no_action", "actnorm+blind".
Ally parts (at most one):
  native            unchanged
  no_ally           zero the whole ally block
  ally_noise        replace the ally block with U(0,1) noise
  ally_no_action    zero only allies' last-action features (last_movement_x/y, last_targeted)
  ally_action_only  keep only allies' last-action features
  ally_dropoutP     drop each agent's ally block with prob P/100 every step
Extra parts:
  ground   "grounded teammate targets": remove the arbitrary action id from ally rows and instead write,
           into each enemy row's last_targeted column, the fraction of (other) allies that attacked that
           enemy last step. Same information about who-hits-whom, but tied to the referent, not a label.
           (Overwrites the enemies' own last_targeted values; only written for visible enemies.)
  actnorm  rescale every unit's raw integer `last_targeted` (an action id, up to ~5+n_units) into [0, 1]
  blind    "information asymmetry": agents with even index never observe the enemy block (their own
           features, allies, and the env's available-action mask are unchanged). They must rely on
           teammates (positions, and in particular teammates' last attack targets) to pick targets.
"""
from functools import partial

import jax
import jax.numpy as jnp

import mappo_rnn_smax as base

ACTION_FEATS = ("last_movement_x", "last_movement_y", "last_targeted")
ALLY_PARTS = ("native", "no_ally", "ally_noise", "ally_no_action", "ally_action_only")


def parse(cond):
    parts = cond.split("+")
    ally = [p for p in parts if p in ALLY_PARTS or p.startswith("ally_dropout")]
    assert len(ally) <= 1 and set(parts) - set(ally) <= {"actnorm", "blind", "ground"}, cond
    return (ally[0] if ally else "native"), "actnorm" in parts, "blind" in parts, "ground" in parts


def make_wrapper(cond):
    ally, actnorm, blind, ground = parse(cond)

    class Wrapper(base.SMAXWorldStateWrapper):
        def _mask(self, obs, key):
            env = self._env
            F = len(env.unit_features)
            n = (env.num_allies - 1) * F
            n_en = env.num_enemies * F
            action_cols = jnp.array([f in ACTION_FEATS for f in env.unit_features])
            tgt_col = list(env.unit_features).index("last_targeted")
            if ally.startswith("ally_dropout"):
                per_unit = jnp.ones(F, bool)
                p_drop = int(ally[len("ally_dropout"):]) / 100
            else:
                per_unit = {"native": jnp.ones(F, bool), "no_ally": jnp.zeros(F, bool),
                            "ally_noise": jnp.zeros(F, bool), "ally_no_action": ~action_cols,
                            "ally_action_only": action_cols}[ally]
            keep = jnp.tile(per_unit, env.num_allies - 1)
            scale = 1.0 / (env.num_movement_actions + max(env.num_allies, env.num_enemies))
            for i, a in enumerate(env.agents):
                o = obs[a]
                if actnorm:
                    units = (n + n_en) // F
                    cols = jnp.arange(units) * F + tgt_col
                    o = o.at[cols].multiply(scale)
                if ground:  # raw ids: attack on enemy k has id num_movement_actions + k
                    n_al = env.num_allies - 1
                    tgt = jnp.round(o[jnp.arange(n_al) * F + tgt_col] / (scale if actnorm else 1.0)) - env.num_movement_actions  # (n_al,)
                    hit = (tgt[:, None] == jnp.arange(env.num_enemies)[None]).mean(0)   # (n_en,)
                    hit = hit * (o[n + jnp.arange(env.num_enemies) * F] > 0)  # only for visible enemies
                    o = o.at[jnp.arange(n_al) * F + tgt_col].set(0.0)
                    o = o.at[n + jnp.arange(env.num_enemies) * F + tgt_col].set(hit)
                block = o[:n] * keep
                if ally == "ally_noise":
                    block = jax.random.uniform(jax.random.fold_in(key, i), (n,))
                if ally.startswith("ally_dropout"):
                    block = block * jax.random.bernoulli(jax.random.fold_in(key, 1000 + i), 1 - p_drop)
                o = o.at[:n].set(block)
                if blind and i % 2 == 0:
                    o = o.at[n:n + n_en].set(0.0)
                obs[a] = o
            return obs

        @partial(jax.jit, static_argnums=0)
        def reset(self, key):
            obs, state = super().reset(key)
            return self._mask(obs, key), state

        @partial(jax.jit, static_argnums=0)
        def step(self, key, state, action):
            obs, state, reward, done, info = super().step(key, state, action)
            return self._mask(obs, key), state, reward, done, info

    return Wrapper
