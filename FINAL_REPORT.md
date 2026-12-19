# The Curious CartPole
## Mastering Balance with Deep Q-Learning (DQN)

## 1. Introduction

This project applies Deep Reinforcement Learning to the CartPole-v1
environment. The objective is to train an intelligent agent to balance
a pole attached to a moving cart by selecting left or right actions.

The agent learns through interaction with the environment and receives
rewards for keeping the pole balanced.

## 2. Environment

The project uses Gymnasium CartPole-v1.

The observation contains four values:
- Cart position: horizontal displacement of the cart (nominal observation bounds: -4.8 to 4.8).
- Cart velocity: horizontal speed of the cart (unbounded observation-space limits).
- Pole angle: angle from the upright position in radians (nominal observation bounds: approximately -0.4189 to 0.4189).
- Pole angular velocity: angular speed of the pole (unbounded observation-space limits).

The environment's observation space is a four-dimensional continuous Box. The velocity dimensions use infinite lower and upper bounds; this does not mean physically infinite speed, but that the observation space does not impose a finite clipping bound for those values.

The action space contains two actions:
- Move left
- Move right

The maximum episode length is 500 steps.

## 3. Methodology

### 3.1 Environment and Random Agent
The environment was initialized and tested. A random agent was used
to understand the action space and reward behavior.

### 3.2 Deep Q-Network
A Deep Q-Network was implemented using PyTorch.
The neural network receives the four state values and predicts
Q-values for the two possible actions.

### 3.3 Experience Replay
A Replay Buffer stores previous transitions:
(state, action, reward, next_state, done).

Mini-batches are sampled from this memory to train the network.
This reduces dependence on consecutive experiences.

### 3.4 Target Network
A separate target network is used to calculate more stable target
Q-values. Its weights are periodically synchronized with the
policy network.

### 3.5 Training Configuration

The baseline configuration:
- Training episodes: 500
- Hidden dimensions: 128 and 128
- Learning rate: 0.001
- Replay buffer capacity: 10,000
- Batch size: 64
- Discount factor (gamma): 0.99
- Target network update frequency: 10
- Epsilon-greedy exploration

## 4. Baseline Results

The trained baseline model was evaluated over 20 episodes.

Results:
- Average reward: 271.35
- Maximum reward: 337
- Minimum reward: 246
- Solved threshold: Average reward >= 195
- Result: Solved

The average score represents approximately 54.27% of the maximum
possible episode reward.

## 5. Hyperparameter Experiments

Nine configurations were tested. Each experiment used 100 training
episodes and was evaluated over 10 episodes.

### Learning Rate
- 0.01: 159.1
- 0.001: 188.2
- 0.0001: 431.7

The learning rate 0.0001 achieved the highest score in this group.

### Hidden Dimension
- 64: 158.6
- 128: 163.5
- 256: 168.0

The 256 hidden-unit configuration achieved the highest score in
this group, although the differences were relatively small.

### Replay Buffer Capacity
- 1,000: 174.5
- 10,000: 165.6
- 50,000: 274.4

The 50,000-capacity configuration achieved the highest score in
this group.

These experiments changed one parameter at a time. The best values
from separate groups were not combined into a single tested model.

## 6. Neural Network Architecture Comparison

Three architectures were compared. Each was trained for 200 episodes
and evaluated over 10 episodes.

- Shallow [128]: 245.80
- Deep [256, 128, 64]: 114.70
- Wide [512]: 120.90

The Shallow architecture achieved the highest score in this experiment.
This result applies to the tested training setup and does not prove
that shallow networks are always better.

The architecture experiment is separate from the 500-episode baseline
training, so their scores should not be treated as a direct
equal-training comparison.

## 7. Visualization

The project produces training/validation/loss curves, a five-episode random-agent reward histogram, a policy map, an agent GIF, and an architecture comparison.

### Policy Map
The policy map shows which action the trained agent selects for
different cart positions and pole angles. Cart velocity and pole
angular velocity are fixed at zero in this visualization.

### CartPole Video
An animated GIF records the trained agent interacting with CartPole.
The recorded episode achieved a reward of 479.

### Architecture Comparison
A chart compares the evaluation rewards of the Shallow, Deep,
and Wide neural network architectures.

## 8. Cognitive Connections

### Temporal Difference Error and Dopamine
Temporal Difference learning updates value estimates using the
difference between predicted and observed rewards. This is conceptually
related to reward prediction error in neuroscience.

### Replay Buffer and Memory Consolidation
The replay buffer stores previous experiences and reuses them during
training. This has a conceptual connection to memory replay and
consolidation.

### Exploration and Exploitation
Epsilon-greedy action selection balances trying new actions
(exploration) and choosing actions currently estimated to be best
(exploitation).

### Value-Based Decision Making and the Orbitofrontal Cortex
The network estimates the expected return (Q-value) of each available
action and selects the action with the highest predicted value. This is
a simplified computational analogy to value-guided decision making,
which is often discussed in relation to the orbitofrontal cortex.

### Model-Free and Model-Based Learning
DQN is model-free: it learns action values from experience without
learning an explicit model of the environment's transition dynamics.
Model-free habit learning is often discussed in relation to basal-ganglia
circuits, while model-based planning is often associated with
prefrontal computations. This is a broad conceptual contrast, not a
one-to-one mapping between a neural structure and this algorithm.

These are conceptual connections, not claims that the artificial
network reproduces the full biological mechanisms.

## 9. Discussion and Limitations

The baseline model achieved a high average reward and solved the
CartPole task under the selected evaluation setup.

The experiments show that learning rate, replay buffer capacity,
and network architecture can influence performance.

However:
- Experiments used a limited number of training runs.
- Results can vary due to random initialization and environment seeds.
- The architecture comparison used fewer training episodes than
  the baseline model.
- The policy map fixes both velocity values at zero.

Additional repeated experiments and statistical analysis would
provide stronger evidence.

## 10. Conclusion

This project implemented a Deep Q-Network agent for CartPole-v1.
It included environment testing, experience replay, a target network,
training, evaluation, hyperparameter experiments, architecture
comparison, and visualization.

The baseline model achieved an average reward of 271.35 out of 500
over 20 evaluation episodes, demonstrating successful learning
of the balancing task.

The project illustrates how an agent can learn effective behavior
through trial and error using Deep Reinforcement Learning.

## Project Output Files

- models/cartpole_dqn.pth
- results/training_rewards.csv
- results/validation.csv
- experiments/experiment_results.csv
- experiments/architecture_results.csv
- visualization/policy_map.png
- visualization/architecture_comparison.png
- videos/cartpole_dqn.gif



- visualization/random_agent_histogram.png (five-episode random-agent baseline)
