
import torch
import torch.nn as nn


class MLP(nn.Module):
    def __init__(self, hidden_sizes, dropout):
        super().__init__()

        layers = []
        input_size = 256

        for hidden_size in hidden_sizes:
            layers.extend([
                nn.Linear(input_size, hidden_size),
                nn.BatchNorm1d(hidden_size),
                nn.ReLU(),
                nn.Dropout(dropout)
            ])

            input_size = hidden_size

        layers.append(nn.Linear(input_size, 5))

        self.network = nn.Sequential(*layers)

    def forward(self, x):
        x = x.reshape(x.size(0), -1)
        return self.network(x)
