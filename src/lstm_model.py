"""Small optional PyTorch LSTM artifact with a joblib-friendly prediction wrapper."""
from __future__ import annotations

from typing import Any

import numpy as np


def _network(input_size: int, hidden_size: int) -> Any:
    import torch
    from torch import nn

    class Network(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lstm = nn.LSTM(input_size, hidden_size, batch_first=True)
            self.head = nn.Linear(hidden_size, 1)

        def forward(self, inputs: Any) -> Any:
            sequence, _ = self.lstm(inputs)
            return self.head(sequence[:, -1, :]).squeeze(-1)

    return Network()


class LSTMArtifact:
    """Serializable inference wrapper; torch is imported only when prediction runs."""

    def __init__(self, state: dict[str, np.ndarray], mean: np.ndarray, scale: np.ndarray, hidden_size: int = 24):
        self.state = state
        self.mean = mean
        self.scale = scale
        self.hidden_size = hidden_size

    def predict_sequences(self, sequences: np.ndarray) -> np.ndarray:
        inputs = np.asarray(sequences, dtype=np.float32)
        inputs = (inputs - self.mean) / self.scale
        input_weights = np.asarray(self.state["lstm.weight_ih_l0"], dtype=np.float32)
        recurrent_weights = np.asarray(self.state["lstm.weight_hh_l0"], dtype=np.float32)
        input_bias = np.asarray(self.state["lstm.bias_ih_l0"], dtype=np.float32)
        recurrent_bias = np.asarray(self.state["lstm.bias_hh_l0"], dtype=np.float32)
        head_weights = np.asarray(self.state["head.weight"], dtype=np.float32)
        head_bias = np.asarray(self.state["head.bias"], dtype=np.float32)

        hidden = np.zeros((len(inputs), self.hidden_size), dtype=np.float32)
        cell = np.zeros_like(hidden)
        for step in range(inputs.shape[1]):
            gates = (
                inputs[:, step, :] @ input_weights.T
                + input_bias
                + hidden @ recurrent_weights.T
                + recurrent_bias
            )
            input_gate, forget_gate, candidate, output_gate = np.split(gates, 4, axis=1)
            input_gate = 1.0 / (1.0 + np.exp(-np.clip(input_gate, -60.0, 60.0)))
            forget_gate = 1.0 / (1.0 + np.exp(-np.clip(forget_gate, -60.0, 60.0)))
            output_gate = 1.0 / (1.0 + np.exp(-np.clip(output_gate, -60.0, 60.0)))
            candidate = np.tanh(candidate)
            cell = forget_gate * cell + input_gate * candidate
            hidden = output_gate * np.tanh(cell)

        output = hidden @ head_weights.T + head_bias
        return np.asarray(output, dtype=float).reshape(-1)


def fit_lstm(sequences: np.ndarray, targets: np.ndarray, epochs: int = 10) -> LSTMArtifact:
    import torch

    torch.set_num_threads(1)
    torch.manual_seed(42)
    x = np.asarray(sequences, dtype=np.float32)
    y = np.asarray(targets, dtype=np.float32)
    flat = x.reshape(-1, x.shape[-1])
    mean = flat.mean(axis=0)
    scale = flat.std(axis=0)
    scale[scale < 1e-6] = 1.0
    x = (x - mean) / scale

    model = _network(x.shape[2], 24)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.002)
    loss_fn = torch.nn.MSELoss()
    inputs = torch.as_tensor(x, dtype=torch.float32)
    labels = torch.as_tensor(y, dtype=torch.float32)
    batch_size = min(64, len(x))
    model.train()
    for _ in range(epochs):
        order = torch.randperm(len(x))
        for start in range(0, len(x), batch_size):
            indices = order[start : start + batch_size]
            optimizer.zero_grad()
            loss = loss_fn(model(inputs[indices]), labels[indices])
            loss.backward()
            optimizer.step()
    state = {key: value.detach().cpu().numpy() for key, value in model.state_dict().items()}
    return LSTMArtifact(state, mean.astype(np.float32), scale.astype(np.float32))
