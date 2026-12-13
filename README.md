# AeroTwin – 3D Scaffolding

## Project Overview

AeroTwin is a turbine digital-twin project combining an interactive 3D turbine visualization with the supporting data-preparation workflow for Physics-Informed Neural Networks (PINNs).

## Technologies Used

### Frontend
- React
- Vite
- Three.js
- React Three Fiber
- React Three Drei
- JavaScript
- CSS

### Week 2 Python Backend
- Python
- NumPy
- Pandas
- Matplotlib

## Week 1 – 3D Scaffolding

### Implemented Features
- Interactive 3D turbine rotor with six curved blades
- Automatic rotor rotation
- Start, Stop, and Reset controls
- Adjustable rotation speed and live RPM display
- 3D camera controls and studio lighting
- Responsive control panel
- Turbine information panel and blade interaction

## Week 2 – Collocation Point Generation

### Objective

Generate random spatial coordinates for use as candidate collocation locations in the AeroTwin PINN workflow.

### Implemented Features
1. Generated 10,000 random spatial coordinates (x, y, z).
2. Used NumPy for random coordinate generation with a fixed seed for reproducibility.
3. Exported the coordinates to CSV using Pandas.
4. Created a 3D scatter-plot visualization using Matplotlib.
5. Added a validation script to check point count, coordinate columns, missing values, duplicates, and normalized coordinate bounds.
6. Exported the coordinate array as a NumPy `.npy` file using `float32` for downstream model workflows.

### Backend Structure

```text
backend/
├── collocation_points.py
├── validate_collocation_points.py
├── prepare_pinn_data.py
├── requirements.txt
└── generated/
    ├── collocation_points.csv
    ├── collocation_points_3d.png
    └── pinn_collocation_points.npy
```

### Dataset Details

| Property | Value |
|---|---|
| Number of points | 10,000 |
| Coordinate columns | x, y, z |
| Coordinate domain | [0, 1] on each axis |
| NumPy array shape | (10000, 3) |
| NumPy data type | float32 |
| Random seed | 42 |

**Domain limitation:** The current generator samples uniformly inside a normalized 3D unit cube. It does not yet filter points against the turbine CAD geometry, so the points are not guaranteed to lie inside the physical turbine or blade. Geometry-aware interior and boundary sampling remains a future integration task.

### Set Up the Python Backend

Run these commands from the `backend` directory in Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

### Run the Backend Scripts

Generate the collocation-point CSV and 3D visualization:

```powershell
python collocation_points.py
```

Validate the dataset:

```powershell
python validate_collocation_points.py
```

Prepare the NumPy array for downstream PINN workflows:

```powershell
python prepare_pinn_data.py
```

Generated outputs are saved in `backend/generated/`.

### Load the NumPy Dataset in PyTorch

```python
import numpy as np
import torch

points = np.load("generated/pinn_collocation_points.npy")

collocation_tensor = torch.tensor(
    points,
    dtype=torch.float32,
    requires_grad=True
)

print(collocation_tensor.shape)  # (10000, 3)
```

The exported array contains spatial coordinates only. Time coordinates, boundary-condition data, sensor observations, and physics-residual/loss calculations must be provided by the corresponding PINN implementation.

## Run the Frontend

Install dependencies and start the Vite development server:

```bash
npm install
npm run dev
```

Vite prints the local development URL in the terminal.

## Next Integration Work

- Define the physical computational domain using the turbine geometry.
- Generate geometry-aware interior and boundary collocation points.
- Coordinate the dataset interface with the team's PyTorch and DeepXDE implementations.
- Add time and boundary-condition data when required by the governing physics model.
- Verify physics-residual evaluation at selected collocation locations.
