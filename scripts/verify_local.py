"""Run a small, deterministic-enough local smoke test for XLand-MiniGrid."""

from __future__ import annotations

import jax
import jax.random
import xminigrid
from xminigrid.wrappers import GymAutoResetWrapper


def main() -> None:
    print(f"JAX version: {jax.__version__}")
    print(f"JAX devices: {jax.devices()}")

    benchmark = xminigrid.load_benchmark(name="trivial-21k")
    ruleset = benchmark.sample_ruleset(jax.random.key(0))
    env, env_params = xminigrid.make("XLand-MiniGrid-R1-9x9")
    env_params = env_params.replace(ruleset=ruleset)
    env = GymAutoResetWrapper(env)

    reset_key, step_key = jax.random.split(jax.random.key(1))
    timestep = jax.jit(env.reset)(env_params, reset_key)
    total_reward = 0.0
    for action in [0, 1, 2, 3, 4] * 4:
        step_key, current_key = jax.random.split(step_key)
        del current_key  # The environment is deterministic for this smoke test.
        timestep = jax.jit(env.step)(env_params, timestep, action=action)
        total_reward += float(timestep.reward)

    print(f"Benchmark rulesets: {benchmark.num_rulesets()}")
    print(f"Observation shape: {timestep.observation.shape}")
    print(f"Smoke-test steps: 20, total reward: {total_reward:.3f}")
    print("XLand-MiniGrid local smoke test passed.")


if __name__ == "__main__":
    main()
