
"""
AEROTWIN - Automatic Differentiation Utilities.

Provides:
1. First-order spatial derivatives.
2. Second-order spatial derivatives.
3. Spatial Laplacian calculations.

Governing equations are intentionally kept separate.
"""

import torch
from torch import nn


def _validate_coordinates(coordinates: torch.Tensor) -> None:
    """Validate three-dimensional spatial coordinates."""

    if not isinstance(coordinates, torch.Tensor):
        raise TypeError("Coordinates must be a torch.Tensor.")

    if coordinates.ndim != 2 or coordinates.shape[1] != 3:
        raise ValueError(
            "Coordinates must have shape (batch_size, 3)."
        )

    if coordinates.shape[0] == 0:
        raise ValueError("Coordinates cannot be empty.")

    if not coordinates.is_floating_point():
        raise TypeError("Coordinates must be floating-point tensors.")

    if not torch.isfinite(coordinates).all():
        raise ValueError("Coordinates contain invalid values.")


def calculate_spatial_derivatives(
    model: nn.Module,
    coordinates: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Calculate model outputs and first-order spatial derivatives.

    Returns:
        outputs: (batch_size, output_dim)
        derivatives: (batch_size, output_dim, 3)
    """

    _validate_coordinates(coordinates)

    coords = coordinates.detach().clone().requires_grad_(True)

    outputs = model(coords)

    if not isinstance(outputs, torch.Tensor):
        raise TypeError("Model must return a torch.Tensor.")

    if outputs.ndim != 2 or outputs.shape[0] != coords.shape[0]:
        raise ValueError(
            "Model output must have shape (batch_size, output_dim)."
        )

    if outputs.shape[1] == 0:
        raise ValueError("Model output cannot be empty.")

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


def calculate_spatial_second_derivatives(
    model: nn.Module,
    coordinates: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Calculate first-order and second-order spatial derivatives.

    Returns:
        outputs:
            (batch_size, output_dim)

        first_derivatives:
            (batch_size, output_dim, 3)

        second_derivatives:
            (batch_size, output_dim, 3, 3)

    Spatial dimensions:
        0 = x
        1 = y
        2 = z
    """

    outputs, first_derivatives = calculate_spatial_derivatives(
        model,
        coordinates,
    )

    coords = coordinates.detach().clone().requires_grad_(True)

    # Recalculate outputs using the differentiable coordinates.
    outputs = model(coords)

    second_derivative_list = []

    for output_index in range(outputs.shape[1]):

        first_gradient = torch.autograd.grad(
            outputs=outputs[:, output_index].sum(),
            inputs=coords,
            create_graph=True,
            retain_graph=True,
        )[0]

        coordinate_second_derivatives = []

        for coordinate_index in range(3):

            component = first_gradient[:, coordinate_index]

            if component.requires_grad:

                second_gradient = torch.autograd.grad(
                    outputs=component.sum(),
                    inputs=coords,
                    create_graph=True,
                    retain_graph=True,
                    allow_unused=True,
                )[0]

                if second_gradient is None:
                    second_gradient = torch.zeros_like(coords)

            else:
                second_gradient = torch.zeros_like(coords)

            coordinate_second_derivatives.append(
                second_gradient
            )

        output_second_derivatives = torch.stack(
            coordinate_second_derivatives,
            dim=1,
        )

        second_derivative_list.append(
            output_second_derivatives
        )

    second_derivatives = torch.stack(
        second_derivative_list,
        dim=1,
    )

    return outputs, first_derivatives, second_derivatives


def calculate_spatial_laplacian(
    second_derivatives: torch.Tensor,
) -> torch.Tensor:
    """
    Calculate the spatial Laplacian from second derivatives.

    Input:
        (batch_size, output_dim, 3, 3)

    Output:
        (batch_size, output_dim)
    """

    if not isinstance(second_derivatives, torch.Tensor):
        raise TypeError(
            "Second derivatives must be a torch.Tensor."
        )

    if (
        second_derivatives.ndim != 4
        or second_derivatives.shape[2:] != (3, 3)
    ):
        raise ValueError(
            "Second derivatives must have shape "
            "(batch_size, output_dim, 3, 3)."
        )

    if second_derivatives.numel() == 0:
        raise ValueError("Second derivatives cannot be empty.")

    if not second_derivatives.is_floating_point():
        raise TypeError(
            "Second derivatives must be floating-point tensors."
        )

    if not torch.isfinite(second_derivatives).all():
        raise ValueError(
            "Second derivatives contain invalid values."
        )

    laplacian = (
        second_derivatives[:, :, 0, 0]
        + second_derivatives[:, :, 1, 1]
        + second_derivatives[:, :, 2, 2]
    )

    return laplacian
