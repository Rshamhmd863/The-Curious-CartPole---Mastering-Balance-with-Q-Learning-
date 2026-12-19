# The Curious CartPole - Mastering Balance with DQN

## Project Overview
This project trains a Deep Q-Network (DQN) agent to balance a pole on a moving cart.

## Environment
- Gymnasium CartPole-v1
- Four state variables
- Two possible actions
- Maximum 500 steps per episode

## DQN Architecture
- Input: 4
- Hidden Layer 1: 128 neurons
- Hidden Layer 2: 128 neurons
- Output: 2 Q-values
- Activation: ReLU

## Main Components
- environment.py: Environment setup and random agent.
- replay_buffer.py: Experience replay memory.
- dqn_model.py: Neural network.
- train.py: DQN training.
- evaluate.py: Model evaluation.
- experiments.py: Hyperparameter experiments.
- main.py: Main execution.

## Run
Activate the virtual environment and execute:

python main.py

## Results
- models/: Trained model.
- results/: CSV files.
- visualization/: Training graphs.
- experiments/: Experiment comparisons.

## One-command final verification (Windows PowerShell)

```powershell
powershell -ExecutionPolicy Bypass -File .\RUN_FINALIZE.ps1
```

This verifies the existing trained model and recorded experiment results, generates the Stage 1 random-agent histogram, refreshes visualizations and dashboard data, executes the analysis notebook, and writes `FINAL_AUDIT.txt`. It does not retrain or overwrite the existing baseline.
