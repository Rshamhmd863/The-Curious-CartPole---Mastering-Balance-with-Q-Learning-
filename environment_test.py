"""Stage 1: CartPole environment inspection and five-episode random baseline."""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from environment import create_environment

OUTPUT = Path("visualization")
OUTPUT.mkdir(exist_ok=True)

env = create_environment()
state, info = env.reset(seed=42)
print("=" * 60)
print("CARTPOLE-V1 ENVIRONMENT INSPECTION")
print("=" * 60)
print("State space shape:", env.observation_space.shape)
print("Action space size:", env.action_space.n)
print("Initial observation:", state)
print("Maximum episode steps:", env.spec.max_episode_steps)
print("Observation lower bounds:", env.observation_space.low)
print("Observation upper bounds:", env.observation_space.high)
print("\nState variables:")
for name, value in zip(
    ["Cart position", "Cart velocity", "Pole angle", "Pole angular velocity"],
    state
):
    print(f"  {name}: {value:.6f}")
env.close()

random_env = create_environment()
rewards = []
for episode in range(5):
    state, info = random_env.reset(seed=episode)
    total_reward = 0.0
    done = False
    while not done:
        action = random_env.action_space.sample()
        state, reward, terminated, truncated, info = random_env.step(action)
        total_reward += reward
        done = terminated or truncated
    rewards.append(total_reward)
    print(f"Random episode {episode + 1}: {total_reward:.0f}")
random_env.close()

print("\nRandom-agent average reward:", float(np.mean(rewards)))
print("Random-agent minimum reward:", float(np.min(rewards)))
print("Random-agent maximum reward:", float(np.max(rewards)))

plt.figure(figsize=(8, 5))
plt.hist(rewards, bins=5, edgecolor="black")
plt.xlabel("Episode reward")
plt.ylabel("Frequency")
plt.title("Random Agent Reward Distribution (5 Episodes)")
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig(OUTPUT / "random_agent_histogram.png", dpi=160)
plt.close()
print("Histogram saved: visualization/random_agent_histogram.png")
print("\nSTAGE 1 TEST COMPLETED")
