
"""
AEROTWIN - PINN Training Pipeline

Features:
1. Model initialization
2. Optimizer configuration
3. Standard supervised training
4. Mini-batch DataLoader training
5. Loss tracking
6. Model checkpoint saving
7. Training history export

Synthetic targets are used only for software pipeline testing.
This is not a physical turbine airflow simulation.
"""

import csv
from pathlib import Path
from typing import Callable, Optional

import torch
import torch.nn as nn
import torch.optim as optim

from pinn.pinn_model import PINNModel


class PINNTrainer:

    def __init__(
        self,
        model: nn.Module,
        learning_rate: float = 0.001,
        device: str = "cpu",
    ):

        self.device = torch.device(device)
        self.model = model.to(self.device)

        self.optimizer = optim.Adam(
            self.model.parameters(),
            lr=learning_rate,
        )

        self.criterion = nn.MSELoss()
        self.history = []

    def _validate_training_data(
        self,
        coordinates: torch.Tensor,
        targets: torch.Tensor,
    ):

        if coordinates.ndim != 2 or coordinates.shape[1] != 3:
            raise ValueError("Coordinates must have shape (N, 3).")

        if targets.ndim != 2:
            raise ValueError("Targets must be a 2D tensor.")

        if coordinates.shape[0] != targets.shape[0]:
            raise ValueError("Input and target batch sizes differ.")

        if coordinates.shape[0] == 0:
            raise ValueError("Training data cannot be empty.")

        if targets.shape[1] != self.model.output_dim:
            raise ValueError(
                "Target dimension does not match model output."
            )

        if not torch.isfinite(coordinates).all():
            raise ValueError("Coordinates contain invalid values.")

        if not torch.isfinite(targets).all():
            raise ValueError("Targets contain invalid values.")

    def train(
        self,
        coordinates: torch.Tensor,
        targets: torch.Tensor,
        epochs: int = 100,
    ):
        """Train using complete coordinate and target tensors."""

        if epochs <= 0:
            raise ValueError("Epochs must be positive.")

        coordinates = coordinates.to(
            self.device,
            dtype=torch.float32,
        )

        targets = targets.to(
            self.device,
            dtype=torch.float32,
        )

        self._validate_training_data(coordinates, targets)

        self.history = []

        for epoch in range(1, epochs + 1):

            self.model.train()
            self.optimizer.zero_grad()

            predictions = self.model(coordinates)
            loss = self.criterion(predictions, targets)

            loss.backward()
            self.optimizer.step()

            loss_value = loss.item()

            self.history.append({
                "epoch": epoch,
                "loss": loss_value,
            })

            if epoch == 1 or epoch % 10 == 0 or epoch == epochs:
                print(
                    f"Epoch [{epoch}/{epochs}] "
                    f"Loss: {loss_value:.8f}"
                )

        return self.history

    def train_loader(
        self,
        loader,
        target_fn: Callable[[torch.Tensor], torch.Tensor],
        epochs: int = 1,
        max_batches: Optional[int] = None,
    ):
        """
        Train using a DataLoader.

        target_fn receives coordinate batches and returns
        corresponding reference targets.

        max_batches limits batches for testing.
        None processes the complete loader.
        """

        if epochs <= 0:
            raise ValueError("Epochs must be positive.")

        if not callable(target_fn):
            raise TypeError("target_fn must be callable.")

        if max_batches is not None and max_batches <= 0:
            raise ValueError("max_batches must be positive.")

        self.history = []

        for epoch in range(1, epochs + 1):

            self.model.train()

            total_loss = 0.0
            total_records = 0
            processed_batches = 0

            for batch_index, batch in enumerate(loader):

                if max_batches is not None:
                    if batch_index >= max_batches:
                        break

                coordinates = batch[0].to(
                    self.device,
                    dtype=torch.float32,
                )

                targets = target_fn(coordinates)

                if not isinstance(targets, torch.Tensor):
                    raise TypeError(
                        "target_fn must return a torch.Tensor."
                    )

                targets = targets.to(
                    self.device,
                    dtype=torch.float32,
                )

                self._validate_training_data(
                    coordinates,
                    targets,
                )

                self.optimizer.zero_grad()

                predictions = self.model(coordinates)
                loss = self.criterion(predictions, targets)

                loss.backward()
                self.optimizer.step()

                batch_records = coordinates.shape[0]

                total_loss += loss.item() * batch_records
                total_records += batch_records
                processed_batches += 1

            if processed_batches == 0:
                raise ValueError("DataLoader produced no batches.")

            average_loss = total_loss / total_records

            self.history.append({
                "epoch": epoch,
                "loss": average_loss,
            })

            print(
                f"Epoch [{epoch}/{epochs}] "
                f"Loss: {average_loss:.8f} "
                f"| Batches: {processed_batches} "
                f"| Records: {total_records}"
            )

        return self.history

    def save_checkpoint(self, filepath: str):
        """Save model and optimizer state."""

        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)

        torch.save(
            {
                "model_state_dict": self.model.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "history": self.history,
                "input_dim": self.model.input_dim,
                "output_dim": self.model.output_dim,
            },
            path,
        )

        print(f"Checkpoint saved: {path}")

    def export_history(self, filepath: str):
        """Export training history to CSV."""

        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)

        with path.open(
            "w",
            newline="",
            encoding="utf-8",
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=["epoch", "loss"],
            )

            writer.writeheader()
            writer.writerows(self.history)

        print(f"Training history saved: {path}")


def main():

    torch.manual_seed(42)

    print("AEROTWIN PINN Training Pipeline")
    print("--------------------------------")

    # Synthetic data for software testing only.
    coordinates = torch.rand(100, 3)

    targets = torch.cat(
        [
            coordinates[:, 0:1],
            coordinates[:, 1:2],
            coordinates[:, 2:3],
            coordinates.sum(dim=1, keepdim=True),
        ],
        dim=1,
    )

    model = PINNModel(
        input_dim=3,
        output_dim=4,
        hidden_layers=(64, 64, 64, 64),
        activation="tanh",
    )

    trainer = PINNTrainer(
        model=model,
        learning_rate=0.001,
        device="cpu",
    )

    trainer.train(
        coordinates=coordinates,
        targets=targets,
        epochs=100,
    )

    trainer.save_checkpoint(
        "generated/pinn_test_checkpoint.pth"
    )

    trainer.export_history(
        "generated/pinn_test_training_history.csv"
    )

    print("--------------------------------")
    print("Training pipeline test completed.")
    print("Note: Synthetic data only.")


if __name__ == "__main__":
    main()
