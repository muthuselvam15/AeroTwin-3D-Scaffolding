# AeroTwin - Week 2 Technical Progress Report

## 1. Overview

Week 2 focused on turbine geometry verification, computational domain
definition, structured collocation point generation, sampling validation,
and final dataset packaging for the AeroTwin project.

## 2. Turbine Geometry

- Turbine geometry inspected and repaired.
- Rotor plane: XZ.
- Shaft axis: Y.
- Provisional airflow convention: +Y (pending project-team confirmation).
- The current inlet/outlet planes and wake sampling are arranged for flow from minimum Y to maximum Y.
- Mesh validation: watertight and winding consistent.
- Geometry contains 9 separate closed components.

## 3. Computational Domain

The computational domain was defined using the turbine reference
dimension D = 5.5 model units.

| Axis | Minimum | Maximum |
|---|---:|---:|
| X | -27.5 | 27.5 |
| Y | -27.5 | 82.5 |
| Z | -27.5 | 27.5 |

The inlet is located at Y = -27.5 and the outlet at Y = 82.5. The provisional flow direction is +Y.

## 4. Structured Collocation Points

| Region | Number of points |
|---|---:|
| Global interior | 20,000 |
| Near-blade interior | 10,000 |
| Wake sampling region | 20,000 |
| **Total interior points** | **50,000** |

The near-blade and wake datasets are sampling regions. They are not
proof of a resolved physical boundary layer or a computed wake field.

## 5. Boundary Coordinate Records

| Boundary | Records |
|---|---:|
| Inlet | 3,136 |
| Outlet | 3,136 |
| X minimum | 6,216 |
| X maximum | 6,216 |
| Z minimum | 6,216 |
| Z maximum | 6,216 |
| **Total** | **31,136** |

Boundary records retain their face labels. Repeated coordinates at
shared edges and corners are preserved.

## 6. Sampling Validation

- Global, near-blade, and wake point counts validated.
- Interior coordinates are unique.
- No interior points were classified inside the turbine.
- All checked coordinates are within the computational domain.
- Near-blade distance screening passed.
- Wake Y-coverage screening passed.
- Global grid-coverage screening passed.
- Sampling region validation result: PASS.

## 7. Final Dataset Export

The final packaged dataset contains:

| Dataset | Records |
|---|---:|
| Interior collocation points | 50,000 |
| Boundary coordinate records | 31,136 |
| **Total** | **81,136** |

Export files:

- `backend/generated/final_collocation_dataset.csv`
- `backend/generated/week2_final_dataset_report.json`

The combined coordinate array was also generated locally as
`final_collocation_points.npy`.

## 8. Current Limitations

- Physical boundary-condition values have not yet been assigned.
- PINN training has not yet been performed.
- No CFD solution or physical flow prediction is claimed.
- Near-blade and wake samples are sampling distributions, not
  validated physical flow solutions.
- The turbine mesh consists of 9 separate closed components and
  has not been fused into one solid.

## 9. Week 2 Status

Geometry verification, computational domain definition, structured
collocation generation, sampling validation, and final dataset
packaging have been completed.

**Final dataset export validation: PASS.**

The physical airflow orientation must be confirmed with the project team before assigning PINN boundary-condition values. Further PINN preparation also requires defining the governing equations and physical parameters.
