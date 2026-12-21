
"""
AEROTWIN - Automatic differentiation utilities.

Calculates spatial derivatives of neural network outputs
with respect to input coordinates.

No governing equations are assumed in this module.
"""

import torch
from torch import nn


def calculate_spatial_derivatives(
    model: nn.Module,
    coordinates: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Calculate neural-network outputs and their spatial derivatives.

    Args:
        model: PINN neural network.
        coordinates: Tensor with shape (batch_size, 3).

    Returns:
        outputs:
            Shape (batch_size, output_dim).

        derivatives:
            Shape (batch_size, output_dim, 3).
            Last dimension corresponds to x, y, z.
    """

    if coordinates.ndim != 2 or coordinates.shape[1] != 3:
        raise ValueError(
            "Coordinates must have shape (batch_size, 3)."
        )

    coords = coordinates.detach().clone().requires_grad_(True)

    outputs = model(coords)

    derivative_list = []

    for output_index in range(outputs.shape[1]):
        gradient = torch.autograd.grad(
            outputs=outputs[:, output_index].sum(),
            inputs=coords,
            create_graph=True,
            retain_graph=True,
        )[0]

        derivative_list.append(gradient)

    derivatives = torch.stack(derivative_list, dim=1)

    return outputs, derivatives
