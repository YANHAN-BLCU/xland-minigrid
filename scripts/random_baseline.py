"""Evaluate a random policy on sampled XLand-MiniGrid tasks."""

from __future__ import annotations

import argparse

import jax
import jax.random
import xminigrid


def run(episodes: int, seed: int) -> tuple[float, float, float]:
    benchmark = xminigrid.load_benchmark("trivial-21k")
    env, base_params = xminigrid.make("XLand-MiniGrid-R1-9x9")
    reset = jax.jit(env.reset)
    step = jax.jit(env.step)
    rng = jax.random.key(seed)
    successes = 0
    rewards: list[float] = []
    lengths: list[int] = []

    for _ in range(episodes):
        rng, ruleset_key, reset_key = jax.random.split(rng, 3)
        params = base_params.replace(ruleset=benchmark.sample_ruleset(ruleset_key))
        timestep = reset(params, reset_key)
        episode_reward = 0.0
        length = 0
        while not bool(timestep.last()):
            rng, action_key = jax.random.split(rng)
            action = jax.random.randint(action_key, (), 0, env.num_actions(params))
            timestep = step(params, timestep, action)
            episode_reward += float(timestep.reward)
            length += 1
        rewards.append(episode_reward)
        lengths.append(length)
        successes += int(episode_reward > 0.0)

    return successes / episodes, sum(rewards) / episodes, sum(lengths) / episodes


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=128)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    success_rate, mean_reward, mean_length = run(args.episodes, args.seed)
    print(f"Episodes: {args.episodes}")
    print(f"Random success rate: {success_rate:.3f}")
    print(f"Random mean return: {mean_reward:.3f}")
    print(f"Random mean episode length: {mean_length:.1f}")


if __name__ == "__main__":
    main()
