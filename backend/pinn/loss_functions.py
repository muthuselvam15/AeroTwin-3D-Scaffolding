
"""
AEROTWIN - PINN loss functions.

Provides generic loss calculations for:
1. Interior residuals
2. Boundary conditions
3. Weighted total loss

Governing equations are intentionally kept separate.
"""

import torch


def _validate_matching_shapes(
    predicted: torch.Tensor,
    target: torch.Tensor,
) -> None:
    if predicted.shape != target.shape:
        raise ValueError(
            f"Shape mismatch: {predicted.shape} != {target.shape}"
        )

    if not predicted.is_floating_point():
        raise TypeError("Predicted values must be floating-point tensors.")

    if not target.is_floating_point():
        raise TypeError("Target values must be floating-point tensors.")


def residual_loss(residual: torch.Tensor) -> torch.Tensor:
    """
    Calculate mean squared interior residual.

    The residual must be calculated from an independently
    defined governing equation.
    """

    if residual.numel() == 0:
        raise ValueError("Residual tensor cannot be empty.")

    if not residual.is_floating_point():
        raise TypeError("Residual must be a floating-point tensor.")

    return torch.mean(residual ** 2)


def boundary_condition_loss(
    predicted: torch.Tensor,
    target: torch.Tensor,
) -> torch.Tensor:
    """Calculate mean squared boundary-condition error."""

    _validate_matching_shapes(predicted, target)

    return torch.mean((predicted - target) ** 2)


def data_loss(
    predicted: torch.Tensor,
    target: torch.Tensor,
) -> torch.Tensor:
    """Calculate mean squared error against reference data."""

    _validate_matching_shapes(predicted, target)

    return torch.mean((predicted - target) ** 2)


def total_pinn_loss(
    interior_residual: torch.Tensor,
    boundary_predictions: torch.Tensor = None,
    boundary_targets: torch.Tensor = None,
    interior_weight: float = 1.0,
    boundary_weight: float = 1.0,
):
    """
    Combine interior and boundary losses.

    Boundary predictions and targets must either both be
    provided or both be omitted.

    Returns:
        total: Combined loss tensor.
        components: Dictionary containing individual losses.
    """

    if interior_weight < 0 or boundary_weight < 0:
        raise ValueError("Loss weights cannot be negative.")

    if (boundary_predictions is None) != (boundary_targets is None):
        raise ValueError(
            "Provide both boundary predictions and targets."
        )

    interior = residual_loss(interior_residual)

    if boundary_predictions is not None:
        boundary = boundary_condition_loss(
            boundary_predictions,
            boundary_targets,
        )
    else:
        boundary = torch.zeros_like(interior)

    total = (
        interior_weight * interior
        + boundary_weight * boundary
    )

    components = {
        "interior": interior,
        "boundary": boundary,
        "total": total,
    }

    return total, components
