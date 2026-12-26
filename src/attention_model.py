"""Compact attention-based sequence model for hourly weather forecasts."""
from __future__ import annotations

from typing import Any

import numpy as np


def _network(input_size: int, hidden_size: int, heads: int, layers: int, sequence_length: int) -> Any:
    import torch
    from torch import nn

    class Network(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.input_projection = nn.Linear(input_size, hidden_size)
            self.position = nn.Parameter(torch.zeros(1, sequence_length, hidden_size))
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=hidden_size,
                nhead=heads,
                dim_feedforward=hidden_size * 2,
                dropout=0.1,
                activation="gelu",
                batch_first=True,
                norm_first=False,
            )
            self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=layers)
            self.head = nn.Sequential(nn.LayerNorm(hidden_size), nn.Linear(hidden_size, 1))

        def forward(self, inputs: Any) -> Any:
            sequence = self.input_projection(inputs)
            sequence = sequence + self.position[:, : sequence.shape[1], :]
            sequence = self.encoder(sequence)
            return self.head(sequence[:, -1, :]).squeeze(-1)

    return Network()


class AttentionArtifact:
    """Serializable model wrapper that stores weights as NumPy arrays."""

    def __init__(
        self,
        state: dict[str, np.ndarray],
        mean: np.ndarray,
        scale: np.ndarray,
        hidden_size: int = 32,
        heads: int = 4,
        layers: int = 2,
        sequence_length: int = 24,
    ):
        self.state = state
        self.mean = mean
        self.scale = scale
        self.hidden_size = hidden_size
        self.heads = heads
        self.layers = layers
        self.sequence_length = sequence_length

    def predict_sequences(self, sequences: np.ndarray) -> np.ndarray:
        import torch

        inputs = np.asarray(sequences, dtype=np.float32)
        if inputs.ndim != 3 or inputs.shape[1] > self.sequence_length:
            raise ValueError("Attention model input must be a batch of hourly sequences.")
        inputs = (inputs - self.mean) / self.scale
        model = _network(
            inputs.shape[2],
            self.hidden_size,
            self.heads,
            self.layers,
            self.sequence_length,
        )
        model.load_state_dict({key: torch.as_tensor(value) for key, value in self.state.items()})
        model.eval()
        with torch.no_grad():
            predictions = model(torch.as_tensor(inputs, dtype=torch.float32))
        return predictions.cpu().numpy().astype(float)


def fit_attention(
    sequences: np.ndarray,
    targets: np.ndarray,
    epochs: int = 8,
    hidden_size: int = 32,
    heads: int = 4,
    layers: int = 2,
) -> AttentionArtifact:
    import torch

    torch.set_num_threads(1)
    torch.manual_seed(42)
    x = np.asarray(sequences, dtype=np.float32)
    y = np.asarray(targets, dtype=np.float32)
    if x.ndim != 3 or not len(x) or len(x) != len(y):
        raise ValueError("Training requires matching sequence and target batches.")
    if hidden_size % heads:
        raise ValueError("Attention width must be divisible by the number of heads.")
    flat = x.reshape(-1, x.shape[-1])
    mean = flat.mean(axis=0)
    scale = flat.std(axis=0)
    scale[scale < 1e-6] = 1.0
    x = (x - mean) / scale

    model = _network(x.shape[2], hidden_size, heads, layers, x.shape[1])
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=1e-4)
    loss_fn = torch.nn.MSELoss()
    inputs = torch.as_tensor(x, dtype=torch.float32)
    labels = torch.as_tensor(y, dtype=torch.float32)
    batch_size = min(64, len(x))
    model.train()
    for _ in range(epochs):
        order = torch.randperm(len(x))
        for start in range(0, len(x), batch_size):
            indices = order[start : start + batch_size]
            batch_inputs = inputs[indices]
            batch_labels = labels[indices]
            optimizer.zero_grad()
            loss = loss_fn(model(batch_inputs), batch_labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

    state = {key: value.detach().cpu().numpy() for key, value in model.state_dict().items()}
    return AttentionArtifact(
        state,
        mean.astype(np.float32),
        scale.astype(np.float32),
        hidden_size,
        heads,
        layers,
        x.shape[1],
    )
