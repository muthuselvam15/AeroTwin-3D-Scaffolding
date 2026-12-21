
"""
AEROTWIN - Collocation Dataset Sampling

Features:
1. Interior and boundary separation
2. Region-based sampling
3. Boundary-based sampling
4. Reproducible random shuffling
5. Configurable mini-batches

Original dataset is never modified.
"""

from collections import defaultdict

import numpy as np
import torch

from torch.utils.data import DataLoader, TensorDataset

from pinn.data_loader import load_collocation_dataset


def create_loader(
    coordinates: torch.Tensor,
    batch_size: int,
    seed: int,
    shuffle: bool = True,
):
    """Create a reproducible DataLoader."""

    if batch_size <= 0:
        raise ValueError("Batch size must be positive.")

    if coordinates.ndim != 2 or coordinates.shape[1] != 3:
        raise ValueError("Coordinates must have shape (N, 3).")

    if coordinates.shape[0] == 0:
        raise ValueError("Cannot create a loader from empty data.")

    generator = torch.Generator()
    generator.manual_seed(seed)

    dataset = TensorDataset(coordinates)

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=False,
        generator=generator,
    )


def prepare_sampling_loaders(
    batch_size: int = 1024,
    seed: int = 42,
):
    """
    Prepare loaders for interior, boundary,
    individual sampling regions and boundary faces.
    """

    dataset = load_collocation_dataset()

    coordinates = dataset["coordinates"]
    dataframe = dataset["dataframe"]

    region_values = dataframe["region"].astype(str).to_numpy()
    boundary_values = dataframe["boundary"].astype(str).to_numpy()

    loaders = {
        "interior": create_loader(
            coordinates[torch.from_numpy(
                np.array(region_values != "boundary", copy=True)
            )],
            batch_size,
            seed,
        ),
        "boundary": create_loader(
            coordinates[torch.from_numpy(
                np.array(region_values == "boundary", copy=True)
            )],
            batch_size,
            seed + 1,
        ),
        "regions": {},
        "boundaries": {},
    }

    # Separate interior sampling regions.
    for index, region in enumerate(
        ["global", "near_blade", "wake"]
    ):
        mask = np.array(
            region_values == region,
            dtype=np.bool_,
            copy=True,
        )

        region_coordinates = coordinates[
            torch.from_numpy(mask)
        ]

        loaders["regions"][region] = create_loader(
            region_coordinates,
            batch_size,
            seed + 10 + index,
        )

    # Separate boundary faces.
    unique_boundaries = sorted(
        set(boundary_values[region_values == "boundary"])
    )

    for index, boundary in enumerate(unique_boundaries):

        mask = np.array(
            (region_values == "boundary")
            & (boundary_values == boundary),
            dtype=np.bool_,
            copy=True,
        )

        boundary_coordinates = coordinates[
            torch.from_numpy(mask)
        ]

        loaders["boundaries"][boundary] = create_loader(
            boundary_coordinates,
            batch_size,
            seed + 20 + index,
        )

    return loaders


def main():

    print("AEROTWIN Dataset Sampling")
    print("-------------------------")

    batch_size = 1024

    loaders = prepare_sampling_loaders(
        batch_size=batch_size,
        seed=42,
    )

    print("Batch size:", batch_size)

    print("\nMain datasets:")

    for name in ["interior", "boundary"]:
        loader = loaders[name]

        print(
            f"{name}: "
            f"{len(loader.dataset)} records, "
            f"{len(loader)} batches"
        )

    print("\nInterior regions:")

    for name, loader in loaders["regions"].items():
        print(
            f"{name}: "
            f"{len(loader.dataset)} records, "
            f"{len(loader)} batches"
        )

    print("\nBoundary faces:")

    for name, loader in loaders["boundaries"].items():
        print(
            f"{name}: "
            f"{len(loader.dataset)} records, "
            f"{len(loader)} batches"
        )

    # Verify one interior mini-batch.
    first_batch = next(iter(loaders["interior"]))
    batch_coordinates = first_batch[0]

    print("\nFirst interior batch shape:", batch_coordinates.shape)

    print(
        "Finite batch:",
        torch.isfinite(batch_coordinates).all().item(),
    )

    print("\nDataset sampling test completed.")


if __name__ == "__main__":
    main()
