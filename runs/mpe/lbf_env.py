"""Jumanji Level-Based Foraging behind the JaxMARL MultiAgentEnv interface used by mappo_mpe.py.
Returns each agent's individual reward (its share of the food it helped load); mappo_mpe's INDIV_TO_TEAM averages
them into the team reward, so the individual rewards are the exact credit split (oracle).
Needs jumanji on PYTHONPATH (installed with --no-deps into ext/pydeps)."""
import os as _os
_ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", ".."))  # repository root
from functools import partial

import jax
import jax.numpy as jnp
from jaxmarl.environments.spaces import Box, Discrete
from jumanji.environments import LevelBasedForaging
from jumanji.environments.routing.lbf.generator import RandomGenerator


class LBF:
    def __init__(self, num_agents, grid_size, num_food, fov=None, max_agent_level=2, force_coop=False, time_limit=50,
                 reward_scale=1.0):  # jumanji normalizes each episode's food to sum to 1, so per-step rewards are ~1e-3
        gen = RandomGenerator(grid_size=grid_size, num_agents=num_agents, num_food=num_food, fov=fov or grid_size,
                              max_agent_level=max_agent_level, force_coop=force_coop)
        self._env = LevelBasedForaging(generator=gen, time_limit=time_limit, normalize_reward=True)
        self.num_agents = num_agents
        self.reward_scale = reward_scale
        self.agents = [f"agent_{i}" for i in range(num_agents)]
        self._obs_dim = self._obs(self._env.reset(jax.random.PRNGKey(0))[1]).shape[-1]

    @staticmethod
    def _obs(ts):  # own view of all agents/food plus the action mask
        return jnp.concatenate([ts.observation.agents_view.astype(jnp.float32),
                                ts.observation.action_mask.astype(jnp.float32)], -1)

    def observation_space(self, agent):
        return Box(-jnp.inf, jnp.inf, (self._obs_dim,))

    def action_space(self, agent):
        return Discrete(6)  # noop, up, right, down, left, load

    @partial(jax.jit, static_argnums=0)
    def reset(self, key):
        st, ts = self._env.reset(key)
        o = self._obs(ts)
        return {a: o[i] for i, a in enumerate(self.agents)}, st

    @partial(jax.jit, static_argnums=0)
    def cf_noop_rewards(self, state, actions):
        """Team reward (mean of individual rewards) had agent i taken noop instead, for each i: simulator difference rewards."""
        a = jnp.stack([jnp.reshape(actions[x], ()) for x in self.agents]).astype(jnp.int32)
        return jax.vmap(lambda i: self._env.step(state, a.at[i].set(0))[1].reward.mean() * self.reward_scale)(jnp.arange(self.num_agents))

    @partial(jax.jit, static_argnums=(0, 3))
    def cf_act_rewards(self, state, actions, act):
        """Team reward had agent i taken action `act` (an int) instead, for each i."""
        a = jnp.stack([jnp.reshape(actions[x], ()) for x in self.agents]).astype(jnp.int32)
        return jax.vmap(lambda i: self._env.step(state, a.at[i].set(act))[1].reward.mean() * self.reward_scale)(jnp.arange(self.num_agents))

    @partial(jax.jit, static_argnums=0)
    def toward_food(self, state, actions):
        """(N,) bool: agent i's action is a move that brings it closer (Manhattan) to the nearest uncollected food, without
        stepping onto a food cell. Ignores blocking by other agents."""
        from jumanji.environments.routing.lbf.constants import MOVES
        a = jnp.stack([jnp.reshape(actions[x], ()) for x in self.agents]).astype(jnp.int32)
        pos, fpos, eaten = state.agents.position, state.food_items.position, state.food_items.eaten
        dist = lambda p: jnp.min(jnp.where(eaten, 10 ** 6, jnp.abs(p[None, :] - fpos).sum(-1)))
        d0 = jax.vmap(dist)(pos)
        d1 = jax.vmap(dist)(pos + MOVES[a])
        return (a >= 1) & (a <= 4) & (d1 < d0) & (d1 >= 1)

    @partial(jax.jit, static_argnums=0)
    def step(self, key, state, actions):  # auto-resets like JaxMARL envs; reward is from the step that ended
        # mappo_mpe passes each action with a trailing axis of 1 (MPE accepts that); jumanji needs scalars
        st, ts = self._env.step(state, jnp.stack([jnp.reshape(actions[a], ()) for a in self.agents]).astype(jnp.int32))
        done = ts.last()
        st_r, ts_r = self._env.reset(key)
        st = jax.tree.map(lambda r, s: jnp.where(done, r, s), st_r, st)
        o = jnp.where(done, self._obs(ts_r), self._obs(ts))
        dones = {a: done for a in self.agents}
        dones["__all__"] = done
        return ({a: o[i] for i, a in enumerate(self.agents)}, st,
                {a: ts.reward[i] * self.reward_scale for i, a in enumerate(self.agents)}, dones, {})
