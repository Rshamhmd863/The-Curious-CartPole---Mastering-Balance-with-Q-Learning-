import os
import numpy as np
import torch

from environment import create_environment
from dqn_model import DQN


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def evaluate(episodes=20, render=False):

    model_path = "models/cartpole_dqn.pth"

    if not os.path.exists(model_path):
        print("Model not found. Train the model first.")
        return

    model = DQN().to(DEVICE)
    model.load_state_dict(
        torch.load(model_path, map_location=DEVICE, weights_only=True)
    )
    model.eval()

    env = create_environment(render=render)

    rewards = []

    for episode in range(episodes):

        state, info = env.reset(seed=2000 + episode)
        total_reward = 0
        done = False

        while not done:

            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(DEVICE)

            with torch.no_grad():
                action = model(state_tensor).argmax(dim=1).item()

            state, reward, terminated, truncated, info = env.step(action)

            total_reward += reward
            done = terminated or truncated

        rewards.append(total_reward)

        print(f"Episode {episode + 1}: Reward = {total_reward}")

    env.close()

    print("\n========== FINAL EVALUATION ==========")
    print("Average Reward:", np.mean(rewards))
    print("Maximum Reward:", np.max(rewards))
    print("Minimum Reward:", np.min(rewards))
    print("Solved (Average >= 195):", np.mean(rewards) >= 195)


if __name__ == "__main__":
    evaluate(episodes=20, render=True)
