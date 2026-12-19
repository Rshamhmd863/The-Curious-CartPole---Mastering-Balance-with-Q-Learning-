import os
import numpy as np
import torch
import gymnasium as gym
import matplotlib.pyplot as plt
import imageio.v2 as imageio

from dqn_model import DQN

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

os.makedirs("videos", exist_ok=True)
os.makedirs("visualization", exist_ok=True)

MODEL_PATH = "models/cartpole_dqn.pth"
if not os.path.exists(MODEL_PATH):
    MODEL_PATH = "architecture_backup/cartpole_dqn.pth"

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError("Original successful model backup not found.")

model = DQN(hidden_dim=128).to(DEVICE)
model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE, weights_only=True))
model.eval()

print("Original successful model loaded.")

# 1. POLICY VISUALIZATION
print("\nCreating Policy Map...")

cart_positions = np.linspace(-2.4, 2.4, 80)
pole_angles = np.linspace(-0.209, 0.209, 80)

policy_map = np.zeros((80, 80))

for i, angle in enumerate(pole_angles):
    for j, position in enumerate(cart_positions):

        state = np.array([
            position,
            0.0,
            angle,
            0.0
        ], dtype=np.float32)

        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(DEVICE)

        with torch.no_grad():
            action = model(state_tensor).argmax(dim=1).item()

        policy_map[i, j] = action

plt.figure(figsize=(10, 7))
plt.imshow(
    policy_map,
    origin="lower",
    extent=[-2.4, 2.4, -0.209, 0.209],
    aspect="auto",
    interpolation="nearest"
)
plt.xlabel("Cart Position")
plt.ylabel("Pole Angle (Radians)")
plt.title("DQN Learned Policy Map")
plt.colorbar(label="Action (0=Left, 1=Right)")
plt.grid(alpha=0.2)
plt.savefig("visualization/policy_map.png", dpi=150)
plt.close()

print("Policy Map saved.")

# 2. RECORD VIDEO
print("\nRecording CartPole Video...")

env = gym.make("CartPole-v1", render_mode="rgb_array")

state, info = env.reset(seed=42)
frames = []
total_reward = 0
done = False

while not done:

    frame = env.render()
    frames.append(frame)

    state_tensor = torch.FloatTensor(state).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        action = model(state_tensor).argmax(dim=1).item()

    state, reward, terminated, truncated, info = env.step(action)

    total_reward += reward
    done = terminated or truncated

frames.append(env.render())
env.close()

video_path = "videos/cartpole_dqn.gif"

imageio.mimsave(
    video_path,
    frames,
    duration=0.04,
    loop=0
)

print("Video saved:", video_path)
print("Episode Reward:", total_reward)

# 3. ARCHITECTURE COMPARISON
print("\nCreating Architecture Comparison...")

import csv

csv_path = "experiments/architecture_results.csv"

if os.path.exists(csv_path):

    names = []
    scores = []

    with open(csv_path, newline="") as file:
        reader = csv.DictReader(file)

        for row in reader:
            names.append(row["Architecture"])
            scores.append(float(row["Evaluation Reward"]))

    plt.figure(figsize=(9, 5))
    bars = plt.bar(names, scores)
    plt.axhline(195, linestyle="--", label="Solved Threshold")
    plt.ylabel("Evaluation Reward")
    plt.title("DQN Architecture Comparison")
    plt.ylim(0, 500)
    plt.legend()
    plt.grid(axis="y")

    for bar, score in zip(bars, scores):
        plt.text(
            bar.get_x() + bar.get_width()/2,
            bar.get_height() + 5,
            f"{score:.1f}",
            ha="center"
        )

    plt.savefig("visualization/architecture_comparison.png", dpi=150)
    plt.close()

    print("Architecture chart saved.")

print("\n========== VISUALIZATION COMPLETED ==========")
print("Policy Map: visualization/policy_map.png")
print("Video: videos/cartpole_dqn.gif")
print("Architecture Chart: visualization/architecture_comparison.png")
