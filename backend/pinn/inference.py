
"""
AEROTWIN - PINN Inference Module

Loads a saved neural network checkpoint and generates
predictions for supplied spatial coordinates.

The current checkpoint is trained on synthetic data.
Its outputs are not physical airflow predictions.
"""

from pathlib import Path

import torch

from pinn.pinn_model import PINNModel


def load_model(checkpoint_path: str, device: str = "cpu"):
    """Load a trained model from a checkpoint."""

    path = Path(checkpoint_path)

    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")

    device = torch.device(device)

    checkpoint = torch.load(
        path,
        map_location=device,
        weights_only=True,
    )

    model = PINNModel(
        input_dim=checkpoint["input_dim"],
        output_dim=checkpoint["output_dim"],
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    return model


def predict(
    model: PINNModel,
    coordinates: torch.Tensor,
) -> torch.Tensor:
    """Generate predictions for spatial coordinates."""

    if coordinates.ndim != 2 or coordinates.shape[1] != 3:
        raise ValueError(
            "Coordinates must have shape (batch_size, 3)."
        )

    if coordinates.shape[0] == 0:
        raise ValueError("Coordinates cannot be empty.")

    if not torch.isfinite(coordinates).all():
        raise ValueError("Coordinates contain invalid values.")

    device = next(model.parameters()).device

    coordinates = coordinates.to(
        device=device,
        dtype=torch.float32,
    )

    model.eval()

    with torch.no_grad():
        predictions = model(coordinates)

    return predictions


def main():

    print("AEROTWIN PINN Inference")
    print("-----------------------")

    checkpoint_path = Path(
        "generated/pinn_test_checkpoint.pth"
    )

    model = load_model(checkpoint_path)

    # Synthetic coordinates for inference testing.
    coordinates = torch.rand(5, 3)

    predictions = predict(model, coordinates)

    print("Input coordinates:")
    print(coordinates)

    print("\nModel predictions:")
    print(predictions)

    print("\nInput shape:", coordinates.shape)
    print("Output shape:", predictions.shape)

    print(
        "Finite predictions:",
        torch.isfinite(predictions).all().item(),
    )

    print("\nInference test completed.")
    print("Note: Synthetic checkpoint only.")


if __name__ == "__main__":
    main()
