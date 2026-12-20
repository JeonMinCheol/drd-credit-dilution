"""Return of the fixed no-op policy in MPE simple_spread (local_ratio 0, N agents = N landmarks, as run_mpe.py): the floor that
review round 3 (12/19, required item 16) asks for next to PRD-MAPPO-shared. Score as in mappo_mpe.py: episode return, mean over
agents (with local_ratio 0 every agent gets the team reward). CPU: JAX_PLATFORMS=cpu python noop_spread.py -> noop_spread.json"""
import json

import jax
import jax.numpy as jnp
import jaxmarl

out = {}
for n in (3, 6, 12, 24, 32):
    env = jaxmarl.make("MPE_simple_spread_v3", num_agents=n, num_landmarks=n, local_ratio=0.0)

    def episode(key):
        obs, st = env.reset(key)

        def body(c, k):
            st, ret = c
            _, st, rew, _, _ = env.step(k, st, {a: jnp.int32(0) for a in env.agents})
            return (st, ret + jnp.mean(jnp.stack([rew[a] for a in env.agents]))), None
        return jax.lax.scan(body, (st, 0.0), jax.random.split(key, env.max_steps))[0][1]
    r = jax.jit(jax.vmap(episode))(jax.random.split(jax.random.PRNGKey(0), 1000))
    out[n] = {"mean": float(r.mean()), "sd": float(r.std()), "episodes": 1000, "steps": int(env.max_steps)}
    print(n, out[n], flush=True)
json.dump(out, open("noop_spread.json", "w"), indent=1)
