# AEROTWIN - Physics Model Assumptions

## 1. Purpose

This document establishes the initial physical modelling requirements for the AEROTWIN Physics-Informed Neural Network.

The governing equations and boundary conditions are not yet confirmed against the project engineering specification.

## 2. Existing PINN Architecture

- Input: Three spatial coordinates (x, y, z).
- Neural network: Configurable fully connected network.
- Activation: Tanh, ReLU and SiLU supported.
- Automatic differentiation: First-order spatial derivatives.
- Loss functions: Generic residual, boundary and data losses.
- Training: Supervised training pipeline.

## 3. Proposed Physical Model

Candidate model: Three-dimensional incompressible Navier-Stokes equations.

Proposed neural network outputs:

- u: X-direction velocity.
- v: Y-direction velocity.
- w: Z-direction velocity.
- p: Pressure.

This output configuration is proposed and has not yet been verified against project requirements.

## 4. Candidate Governing Equations

Continuity:

div(u) = 0

Momentum:

rho * (u dot grad(u)) = -grad(p) + mu * laplacian(u) + f

The momentum equation is a candidate steady-state incompressible formulation.

## 5. Physical Parameters Required

The following information must be confirmed:

- Air density.
- Dynamic viscosity.
- Inlet velocity.
- Inlet pressure or suitable pressure reference.
- Outlet boundary conditions.
- Rotor angular velocity.
- Rotor surface boundary conditions.
- Computational domain dimensions.
- Coordinate system and reference frame.

## 6. Current Limitations

- Physical parameters have not been confirmed.
- Boundary conditions have not been established.
- Governing equations are not implemented yet.
- No physical airflow simulation has been performed.
- No experimental or CFD validation is available.

## 7. Next Implementation Tasks

1. Confirm physical modelling assumptions.
2. Define boundary conditions.
3. Implement first and second spatial derivatives.
4. Implement continuity residual.
5. Implement momentum residuals.
6. Integrate PDE and boundary losses.
7. Test the physics-informed training pipeline.

## 8. Validation Policy

All physical simulation and validation claims must be supported by actual equations, valid physical parameters, appropriate boundary conditions and test evidence.
