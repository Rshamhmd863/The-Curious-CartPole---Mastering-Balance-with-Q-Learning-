import os
import csv
import shutil
import matplotlib.pyplot as plt

from train import train_dqn, evaluate_model


def run_architecture_experiments():

    os.makedirs("architecture_models", exist_ok=True)
    os.makedirs("experiments", exist_ok=True)
    os.makedirs("architecture_backup/pre_architecture_outputs", exist_ok=True)

    backup_dir = "architecture_backup/pre_architecture_outputs"

    files_to_preserve = [
        "results/training_rewards.csv",
        "results/validation.csv",
        "visualization/training_rewards.png",
        "visualization/training_loss.png",
        "visualization/validation_rewards.png"
    ]

    for path in files_to_preserve:
        if os.path.exists(path):
            shutil.copy2(path, os.path.join(backup_dir, os.path.basename(path)))

    model_path = "models/cartpole_dqn.pth"
    original_model = "architecture_backup/cartpole_dqn.pth"

    if not os.path.exists(original_model):
        raise FileNotFoundError("Original successful model backup is missing.")

    configurations = [
        {"name": "Shallow", "hidden_dims": [128]},
        {"name": "Deep", "hidden_dims": [256, 128, 64]},
        {"name": "Wide", "hidden_dims": [512]}
    ]

    results = []

    try:
        for config in configurations:

            name = config["name"]
            print("\n" + "=" * 60)
            print("ARCHITECTURE EXPERIMENT:", name)
            print("Hidden layers:", config["hidden_dims"])
            print("=" * 60)

            model = train_dqn(
                episodes=200,
                hidden_dims=config["hidden_dims"],
                learning_rate=0.001,
                buffer_capacity=10000
            )

            score = evaluate_model(model, episodes=10)

            architecture_model_path = os.path.join(
                "architecture_models",
                name.lower() + ".pth"
            )

            import torch
            torch.save(model.state_dict(), architecture_model_path)

            results.append({
                "Architecture": name,
                "Hidden Layers": str(config["hidden_dims"]),
                "Training Episodes": 200,
                "Evaluation Episodes": 10,
                "Evaluation Reward": score
            })

            print(f"{name} Evaluation Reward: {score:.2f}")

        with open(
            "experiments/architecture_results.csv",
            "w",
            newline=""
        ) as file:
            writer = csv.DictWriter(file, fieldnames=results[0].keys())
            writer.writeheader()
            writer.writerows(results)

        names = [item["Architecture"] for item in results]
        scores = [item["Evaluation Reward"] for item in results]

        plt.figure(figsize=(9, 5))
        bars = plt.bar(names, scores)
        plt.axhline(195, linestyle="--", label="Solved Threshold")
        plt.ylabel("Evaluation Reward")
        plt.xlabel("Architecture")
        plt.title("DQN Architecture Comparison")
        plt.ylim(0, 500)
        plt.legend()
        plt.grid(axis="y")

        for bar, score in zip(bars, scores):
            plt.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 5,
                f"{score:.1f}",
                ha="center"
            )

        plt.savefig("visualization/architecture_comparison.png")
        plt.close()

        print("\n========== ARCHITECTURE RESULTS ==========")
        for item in results:
            print(
                item["Architecture"],
                "| Layers:", item["Hidden Layers"],
                "| Reward:", item["Evaluation Reward"]
            )

        best = max(results, key=lambda item: item["Evaluation Reward"])
        print("\nBest architecture:", best["Architecture"])
        print("Best reward:", best["Evaluation Reward"])

    finally:
        shutil.copy2(original_model, model_path)

        for path in files_to_preserve:
            saved_path = os.path.join(
                backup_dir,
                os.path.basename(path)
            )
            if os.path.exists(saved_path):
                shutil.copy2(saved_path, path)

        print("\nOriginal successful model restored.")
        print("Previous training results restored.")


if __name__ == "__main__":
    run_architecture_experiments()
