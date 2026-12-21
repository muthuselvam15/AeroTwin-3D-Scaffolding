
import torch
import torch.nn as nn


class PINNModel(nn.Module):
    """
    AEROTWIN coordinate-based neural network.

    Input:  x, y, z coordinates.
    Output: Configurable field variables.
    """

    def __init__(
        self,
        output_dim: int,
        input_dim: int = 3,
        hidden_layers: tuple = (64, 64, 64, 64),
        activation: str = "tanh",
    ):
        super().__init__()

        if input_dim <= 0 or output_dim <= 0:
            raise ValueError("Dimensions must be positive.")

        if not hidden_layers or any(width <= 0 for width in hidden_layers):
            raise ValueError("Invalid hidden layer configuration.")

        activation_map = {
            "tanh": nn.Tanh,
            "relu": nn.ReLU,
            "silu": nn.SiLU,
        }

        if activation.lower() not in activation_map:
            raise ValueError("Unsupported activation function.")

        layers = []
        previous_dim = input_dim

        for width in hidden_layers:
            layers.append(nn.Linear(previous_dim, width))
            layers.append(activation_map[activation.lower()]())
            previous_dim = width

        layers.append(nn.Linear(previous_dim, output_dim))

        self.network = nn.Sequential(*layers)
        self.input_dim = input_dim
        self.output_dim = output_dim

    def forward(self, coordinates: torch.Tensor) -> torch.Tensor:

        if coordinates.ndim != 2:
            raise ValueError(
                "Input must have shape (batch_size, input_dim)."
            )

        if coordinates.shape[1] != self.input_dim:
            raise ValueError("Incorrect number of input features.")

        return self.network(coordinates)

    def count_parameters(self) -> int:
        return sum(
            p.numel()
            for p in self.parameters()
            if p.requires_grad
        )
