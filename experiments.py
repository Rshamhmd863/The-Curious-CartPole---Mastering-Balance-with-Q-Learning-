"""Nine one-factor-at-a-time hyperparameter experiments with full metrics.

The baseline checkpoint and baseline training/validation artifacts are restored
after the sweep. The experiment CSV records only values actually measured.
"""
import csv
import os
import shutil
import numpy as np
import pandas as pd
from train import train_dqn, evaluate_model

def run_experiments():
    os.makedirs("experiments", exist_ok=True)
    os.makedirs("architecture_backup", exist_ok=True)
    baseline_model = "architecture_backup/cartpole_dqn.pth"
    if not os.path.exists(baseline_model):
        if not os.path.exists("models/cartpole_dqn.pth"):
            raise FileNotFoundError("Baseline checkpoint is missing.")
        shutil.copy2("models/cartpole_dqn.pth", baseline_model)

    preserve = [
        "models/cartpole_dqn.pth", "results/training_rewards.csv",
        "results/validation.csv", "visualization/training_rewards.png",
        "visualization/training_loss.png", "visualization/validation_rewards.png"
    ]
    os.makedirs("experiments/baseline_preservation", exist_ok=True)
    saved = {}
    for path in preserve:
        if os.path.exists(path):
            dest = os.path.join("experiments/baseline_preservation", os.path.basename(path))
            shutil.copy2(path, dest)
            saved[path] = dest

    configurations = [
        {"name":"LR_0.01","learning_rate":0.01,"hidden_dim":128,"buffer_capacity":10000},
        {"name":"LR_0.001","learning_rate":0.001,"hidden_dim":128,"buffer_capacity":10000},
        {"name":"LR_0.0001","learning_rate":0.0001,"hidden_dim":128,"buffer_capacity":10000},
        {"name":"Hidden_64","learning_rate":0.001,"hidden_dim":64,"buffer_capacity":10000},
        {"name":"Hidden_128","learning_rate":0.001,"hidden_dim":128,"buffer_capacity":10000},
        {"name":"Hidden_256","learning_rate":0.001,"hidden_dim":256,"buffer_capacity":10000},
        {"name":"Buffer_1000","learning_rate":0.001,"hidden_dim":128,"buffer_capacity":1000},
        {"name":"Buffer_10000","learning_rate":0.001,"hidden_dim":128,"buffer_capacity":10000},
        {"name":"Buffer_50000","learning_rate":0.001,"hidden_dim":128,"buffer_capacity":50000}
    ]
    results = []
    try:
        for config in configurations:
            print("\\nRunning experiment:", config["name"])
            model = train_dqn(episodes=100, hidden_dim=config["hidden_dim"],
                              learning_rate=config["learning_rate"],
                              buffer_capacity=config["buffer_capacity"])
            evaluation = evaluate_model(model, episodes=10)
            train_df = pd.read_csv("results/training_rewards.csv")
            val_df = pd.read_csv("results/validation.csv")
            rewards = train_df["Reward"].astype(float)
            rolling = rewards.rolling(20, min_periods=20).mean()
            reached = rolling[rolling >= 195]
            convergence = int(reached.index[0] + 1) if not reached.empty else "Not reached"
            best_validation = float(val_df["Validation Reward"].max()) if len(val_df) else ""
            results.append({
                "Experiment": config["name"],
                "Learning Rate": config["learning_rate"],
                "Hidden Dimension": config["hidden_dim"],
                "Buffer Capacity": config["buffer_capacity"],
                "Training Episodes": 100,
                "Evaluation Episodes": 10,
                "Evaluation Reward": float(evaluation),
                "Best Validation Reward": best_validation,
                "Average Last 20 Training Rewards": float(rewards.tail(20).mean()),
                "Estimated Convergence Episode (20-episode avg >=195)": convergence
            })
            print("Evaluation:", round(float(evaluation), 2),
                  "| Best validation:", best_validation,
                  "| Last-20 average:", round(float(rewards.tail(20).mean()), 2),
                  "| Convergence:", convergence)
        with open("experiments/experiment_results.csv","w",newline="",encoding="utf-8") as f:
            writer=csv.DictWriter(f,fieldnames=list(results[0].keys()))
            writer.writeheader()
            writer.writerows(results)
        print("\\nAll hyperparameter experiments completed.")
    finally:
        for original, backup in saved.items():
            os.makedirs(os.path.dirname(original),exist_ok=True)
            shutil.copy2(backup,original)
        # Ensure the canonical baseline model always comes from the preserved checkpoint.
        shutil.copy2(baseline_model,"models/cartpole_dqn.pth")
        print("Original baseline model and baseline training outputs restored.")

if __name__ == "__main__":
    run_experiments()
