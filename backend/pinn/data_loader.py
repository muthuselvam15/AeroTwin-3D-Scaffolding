
"""
AEROTWIN - Collocation Dataset Loader

Loads the validated Week 2 collocation dataset.

Preserves:
- Spatial coordinates
- Sampling region
- Boundary labels

Does not assign artificial velocity or pressure values.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import torch


REQUIRED_COLUMNS = [
    "x",
    "y",
    "z",
    "region",
    "boundary",
]


def load_collocation_dataset(csv_path=None):

    if csv_path is None:
        csv_path = (
            Path(__file__).resolve().parents[1]
            / "generated"
            / "final_collocation_dataset.csv"
        )

    csv_path = Path(csv_path)

    if not csv_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {csv_path}"
        )

    dataframe = pd.read_csv(csv_path)

    missing = [
        column
        for column in REQUIRED_COLUMNS
        if column not in dataframe.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    if dataframe.empty:
        raise ValueError("Dataset is empty.")

    coordinates = dataframe[
        ["x", "y", "z"]
    ].to_numpy(
        dtype=np.float32,
        copy=True,
    )

    if not np.isfinite(coordinates).all():
        raise ValueError(
            "Coordinate dataset contains NaN or infinite values."
        )

    coordinate_tensor = torch.from_numpy(
        coordinates
    )

    # Explicit writable Boolean arrays.
    interior_mask = np.array(
        dataframe["region"].ne("boundary"),
        dtype=np.bool_,
        copy=True,
    )

    boundary_mask = np.array(
        dataframe["region"].eq("boundary"),
        dtype=np.bool_,
        copy=True,
    )

    interior_coordinates = coordinate_tensor[
        torch.from_numpy(interior_mask)
    ]

    boundary_coordinates = coordinate_tensor[
        torch.from_numpy(boundary_mask)
    ]

    return {
        "coordinates": coordinate_tensor,
        "interior_coordinates": interior_coordinates,
        "boundary_coordinates": boundary_coordinates,
        "region_labels": dataframe["region"].copy(),
        "boundary_labels": dataframe["boundary"].copy(),
        "dataframe": dataframe,
    }


def main():

    print("AEROTWIN Collocation Dataset Loader")
    print("-----------------------------------")

    dataset = load_collocation_dataset()

    print(
        "Total records:",
        len(dataset["coordinates"]),
    )

    print(
        "Interior records:",
        len(dataset["interior_coordinates"]),
    )

    print(
        "Boundary records:",
        len(dataset["boundary_coordinates"]),
    )

    print("\nRegion distribution:")
    print(dataset["region_labels"].value_counts())

    print("\nBoundary distribution:")
    print(dataset["boundary_labels"].value_counts())

    print(
        "\nCoordinate tensor shape:",
        dataset["coordinates"].shape,
    )

    print(
        "Finite coordinates:",
        torch.isfinite(
            dataset["coordinates"]
        ).all().item(),
    )

    print(
        "Interior mask writable:",
        interior_mask_check(dataset),
    )

    print("\nDataset loading completed successfully.")


def interior_mask_check(dataset):
    return (
        len(dataset["interior_coordinates"])
        + len(dataset["boundary_coordinates"])
        == len(dataset["coordinates"])
    )


if __name__ == "__main__":
    main()
