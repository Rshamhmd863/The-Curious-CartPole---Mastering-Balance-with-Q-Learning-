import torch
import torch.nn as nn


class DQN(nn.Module):
    def __init__(self, state_dim=4, hidden_dim=128, action_dim=2, hidden_dims=None):
        super().__init__()

        if hidden_dims is None:
            hidden_dims = [hidden_dim, hidden_dim]

        layers = []
        input_dim = state_dim

        for size in hidden_dims:
            layers.append(nn.Linear(input_dim, size))
            layers.append(nn.ReLU())
            input_dim = size

        layers.append(nn.Linear(input_dim, action_dim))

        self.network = nn.Sequential(*layers)

    def forward(self, state):
        return self.network(state)
