import os
import random
import csv
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt

from environment import create_environment
from replay_buffer import ReplayBuffer
from dqn_model import DQN


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def select_action(state, model, epsilon, action_dim=2):
    if random.random() < epsilon:
        return random.randrange(action_dim)

    state_tensor = torch.FloatTensor(state).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        q_values = model(state_tensor)

    return q_values.argmax(dim=1).item()


def optimize_model(buffer, policy_net, target_net, optimizer,
                   batch_size=64, gamma=0.99):

    if len(buffer) < batch_size:
        return None

    states, actions, rewards, next_states, terminated = buffer.sample(batch_size)

    states = torch.FloatTensor(np.array(states)).to(DEVICE)
    actions = torch.LongTensor(actions).unsqueeze(1).to(DEVICE)
    rewards = torch.FloatTensor(rewards).unsqueeze(1).to(DEVICE)
    next_states = torch.FloatTensor(np.array(next_states)).to(DEVICE)
    terminated = torch.FloatTensor(terminated).unsqueeze(1).to(DEVICE)

    current_q = policy_net(states).gather(1, actions)

    with torch.no_grad():
        next_q = target_net(next_states).max(1)[0].unsqueeze(1)
        target_q = rewards + gamma * next_q * (1 - terminated)

    loss = nn.MSELoss()(current_q, target_q)

    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(policy_net.parameters(), 1.0)
    optimizer.step()

    return loss.item()


def evaluate_model(model, episodes=5):
    env = create_environment()
    scores = []

    model.eval()

    for episode in range(episodes):
        state, info = env.reset(seed=1000 + episode)
        total_reward = 0
        done = False

        while not done:
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(DEVICE)

            with torch.no_grad():
                action = model(state_tensor).argmax(dim=1).item()

            state, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            done = terminated or truncated

        scores.append(total_reward)

    env.close()
    model.train()

    return float(np.mean(scores))


def train_dqn(
    episodes=500,
    hidden_dim=128,
    hidden_dims=None,
    learning_rate=0.001,
    buffer_capacity=10000,
    batch_size=64,
    gamma=0.99,
    target_update_freq=10
):

    os.makedirs("models", exist_ok=True)
    os.makedirs("results", exist_ok=True)
    os.makedirs("visualization", exist_ok=True)

    env = create_environment()

    policy_net = DQN(
        hidden_dim=hidden_dim,
        hidden_dims=hidden_dims
    ).to(DEVICE)

    target_net = DQN(
        hidden_dim=hidden_dim,
        hidden_dims=hidden_dims
    ).to(DEVICE)

    target_net.load_state_dict(policy_net.state_dict())
    target_net.eval()

    optimizer = optim.Adam(policy_net.parameters(), lr=learning_rate)
    buffer = ReplayBuffer(buffer_capacity)

    epsilon = 1.0
    epsilon_min = 0.01
    epsilon_decay = 0.995

    rewards_history = []
    losses_history = []
    validation_history = []

    print("Device:", DEVICE)
    print("Architecture:", hidden_dims if hidden_dims else [hidden_dim, hidden_dim])
    print("Starting DQN Training...")
    print("=" * 55)

    for episode in range(1, episodes + 1):

        state, info = env.reset(seed=episode)
        total_reward = 0
        episode_losses = []
        done = False

        while not done:
            action = select_action(state, policy_net, epsilon)

            next_state, reward, terminated, truncated, info = env.step(action)

            buffer.push(state, action, reward, next_state, terminated)

            state = next_state
            total_reward += reward

            loss = optimize_model(
                buffer,
                policy_net,
                target_net,
                optimizer,
                batch_size,
                gamma
            )

            if loss is not None:
                episode_losses.append(loss)

            done = terminated or truncated

        epsilon = max(epsilon_min, epsilon * epsilon_decay)

        rewards_history.append(total_reward)

        losses_history.append(
            float(np.mean(episode_losses)) if episode_losses else 0.0
        )

        if episode % target_update_freq == 0:
            target_net.load_state_dict(policy_net.state_dict())

        if episode % 50 == 0:
            validation_score = evaluate_model(policy_net, episodes=5)
            validation_history.append((episode, validation_score))

            print(
                f"Episode {episode}/{episodes} | "
                f"Reward: {total_reward:.0f} | "
                f"Validation: {validation_score:.2f} | "
                f"Epsilon: {epsilon:.3f}"
            )

        elif episode % 10 == 0:
            print(
                f"Episode {episode}/{episodes} | "
                f"Reward: {total_reward:.0f} | "
                f"Epsilon: {epsilon:.3f}"
            )

    env.close()

    torch.save(policy_net.state_dict(), "models/cartpole_dqn.pth")

    with open("results/training_rewards.csv", "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["Episode", "Reward", "Loss"])
        for i, (reward, loss) in enumerate(
            zip(rewards_history, losses_history), start=1
        ):
            writer.writerow([i, reward, loss])

    with open("results/validation.csv", "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["Episode", "Validation Reward"])
        writer.writerows(validation_history)

    moving_average = [
        np.mean(rewards_history[max(0, i - 19):i + 1])
        for i in range(len(rewards_history))
    ]

    plt.figure(figsize=(10, 5))
    plt.plot(rewards_history, alpha=0.4, label="Episode Reward")
    plt.plot(moving_average, label="Moving Average (20)")
    plt.xlabel("Episode")
    plt.ylabel("Reward")
    plt.title("DQN Training Rewards")
    plt.legend()
    plt.grid()
    plt.savefig("visualization/training_rewards.png")
    plt.close()

    plt.figure(figsize=(10, 5))
    plt.plot(losses_history)
    plt.xlabel("Episode")
    plt.ylabel("Average Loss")
    plt.title("DQN Training Loss")
    plt.grid()
    plt.savefig("visualization/training_loss.png")
    plt.close()

    if validation_history:
        plt.figure(figsize=(10, 5))
        x, y = zip(*validation_history)
        plt.plot(x, y, marker="o")
        plt.axhline(195, linestyle="--", label="Solved Threshold")
        plt.xlabel("Episode")
        plt.ylabel("Average Reward")
        plt.title("Validation Performance")
        plt.legend()
        plt.grid()
        plt.savefig("visualization/validation_rewards.png")
        plt.close()

    print("\nTraining Finished!")
    print("Model saved: models/cartpole_dqn.pth")

    return policy_net


if __name__ == "__main__":
    train_dqn()
