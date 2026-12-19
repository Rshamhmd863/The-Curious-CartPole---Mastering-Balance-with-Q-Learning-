from train import train_dqn
from evaluate import evaluate


def main():

    print("=" * 55)
    print("THE CURIOUS CARTPOLE - DEEP Q NETWORK PROJECT")
    print("=" * 55)

    print("\n1. Training DQN...")
    train_dqn(episodes=500)

    print("\n2. Evaluating trained model...")
    evaluate(episodes=20, render=False)

    print("\nPROJECT EXECUTION COMPLETED!")


if __name__ == "__main__":
    main()
