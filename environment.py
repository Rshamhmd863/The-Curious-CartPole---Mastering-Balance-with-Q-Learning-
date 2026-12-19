import gymnasium as gym
import numpy as np


def create_environment(render=False):
    """Create and return the CartPole environment."""
    if render:
        return gym.make("CartPole-v1", render_mode="human")
    return gym.make("CartPole-v1")


def inspect_environment():
    env = create_environment()
    state, info = env.reset(seed=42)

    names = [
        "Cart Position",
        "Cart Velocity",
        "Pole Angle",
        "Pole Angular Velocity"
    ]

    print("=" * 55)
    print("CARTPOLE ENVIRONMENT INFORMATION")
    print("=" * 55)

    print("\nState Space Shape:", env.observation_space.shape)
    print("Action Space Size:", env.action_space.n)
    print("Initial Observation:", state)
    print("Observation Space:", env.observation_space)
    print("Action Space:", env.action_space)
    print("Maximum Episode Steps:", env.spec.max_episode_steps)

    print("\nState Variables:")
    for name, value in zip(names, state):
        print(f"{name}: {value:.5f}")

    print("\nObservation Minimum:", env.observation_space.low)
    print("Observation Maximum:", env.observation_space.high)

    env.close()


def run_random_agent(episodes=5):
    env = create_environment()
    rewards = []

    for episode in range(episodes):
        state, info = env.reset(seed=episode)
        total_reward = 0
        done = False

        while not done:
            action = env.action_space.sample()
            state, reward, terminated, truncated, info = env.step(action)

            total_reward += reward
            done = terminated or truncated

        rewards.append(total_reward)
        print(f"Episode {episode + 1}: Reward = {total_reward}")

    print("\nAverage Random Agent Reward:", np.mean(rewards))
    print("Maximum Reward:", np.max(rewards))
    print("Minimum Reward:", np.min(rewards))

    env.close()
    return rewards


if __name__ == "__main__":
    inspect_environment()
    print("\n===== RANDOM AGENT EXPERIMENT =====")
    run_random_agent()
