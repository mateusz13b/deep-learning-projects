from __future__ import annotations

import torch
from torch import nn

from .config import VARIANT_BILSTM, VARIANT_CONV_LSTM, VARIANT_DROPOUT, VARIANT_MEDIUM, VARIANT_SMALL


class MLPClassifier(nn.Module):
    def __init__(self, input_size: int, num_classes: int, variant: str = VARIANT_MEDIUM) -> None:
        super().__init__()
        if variant == VARIANT_SMALL:
            layers: list[nn.Module] = [nn.Linear(input_size, 64), nn.ReLU(), nn.Linear(64, num_classes)]
        elif variant == VARIANT_DROPOUT:
            layers = [
                nn.Linear(input_size, 128),
                nn.ReLU(),
                nn.Dropout(0.3),
                nn.Linear(128, 64),
                nn.ReLU(),
                nn.Dropout(0.2),
                nn.Linear(64, num_classes),
            ]
        else:
            layers = [
                nn.Linear(input_size, 128),
                nn.ReLU(),
                nn.Linear(128, 64),
                nn.ReLU(),
                nn.Linear(64, 32),
                nn.ReLU(),
                nn.Dropout(0.1),
                nn.Linear(32, num_classes),
            ]
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class LSTMClassifier(nn.Module):
    def __init__(self, input_size: int, num_classes: int, variant: str = VARIANT_MEDIUM) -> None:
        super().__init__()
        self.variant = variant
        self.frontend: nn.Module | None = None
        lstm_input_size = input_size

        if variant == VARIANT_SMALL:
            hidden_size, num_layers, dropout, bidirectional, pooled = 64, 1, 0.0, False, False
        elif variant == VARIANT_BILSTM:
            hidden_size, num_layers, dropout, bidirectional, pooled = 128, 2, 0.3, True, True
        elif variant == VARIANT_CONV_LSTM:
            hidden_size, num_layers, dropout, bidirectional, pooled = 128, 2, 0.3, True, True
            self.frontend = nn.Sequential(
                nn.Conv1d(input_size, 64, kernel_size=7, padding=3),
                nn.BatchNorm1d(64),
                nn.ReLU(),
                nn.MaxPool1d(2),
                nn.Conv1d(64, 128, kernel_size=5, padding=2),
                nn.BatchNorm1d(128),
                nn.ReLU(),
                nn.MaxPool1d(2),
            )
            lstm_input_size = 128
        elif variant == VARIANT_DROPOUT:
            hidden_size, num_layers, dropout, bidirectional, pooled = 128, 2, 0.3, True, False
        else:
            hidden_size, num_layers, dropout, bidirectional, pooled = 128, 2, 0.3, True, False

        self.pooled = pooled
        direction_multiplier = 2 if bidirectional else 1
        self.lstm = nn.LSTM(
            input_size=lstm_input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=bidirectional,
        )
        head_input_size = hidden_size * direction_multiplier
        if pooled:
            head_input_size *= 2
        self.head = nn.Sequential(
            nn.Linear(head_input_size, 128 if pooled else 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128 if pooled else 64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.frontend is not None:
            x = x.transpose(1, 2)
            x = self.frontend(x)
            x = x.transpose(1, 2)
        output, _ = self.lstm(x)
        if self.pooled:
            mean_pool = output.mean(dim=1)
            max_pool = output.max(dim=1).values
            return self.head(torch.cat([mean_pool, max_pool], dim=1))
        return self.head(output[:, -1, :])


class CNN1DClassifier(nn.Module):
    def __init__(self, input_channels: int, num_classes: int, variant: str = VARIANT_MEDIUM) -> None:
        super().__init__()
        if variant == VARIANT_SMALL:
            channels = (32, 64)
            dropout = 0.0
        elif variant == VARIANT_DROPOUT:
            channels = (64, 128)
            dropout = 0.3
        else:
            channels = (64, 128)
            dropout = 0.1

        self.features = nn.Sequential(
            nn.Conv1d(input_channels, channels[0], kernel_size=7, padding=3),
            nn.BatchNorm1d(channels[0]),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(channels[0], channels[1], kernel_size=5, padding=2),
            nn.BatchNorm1d(channels[1]),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(channels[1], channels[1], kernel_size=3, padding=1),
            nn.BatchNorm1d(channels[1]),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(channels[1], 64),
            nn.ReLU(),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))
