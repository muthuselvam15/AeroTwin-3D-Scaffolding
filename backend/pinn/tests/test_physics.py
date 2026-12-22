
import unittest

import torch
import torch.nn as nn

from backend.pinn.physics import (
    calculate_spatial_derivatives,
    calculate_spatial_second_derivatives,
    calculate_spatial_laplacian,
)


class PolynomialModel(nn.Module):
    """Analytical model with known first and second derivatives."""

    def forward(self, coordinates):

        x = coordinates[:, 0:1]
        y = coordinates[:, 1:2]
        z = coordinates[:, 2:3]

        return x**2 + 3 * y**2 + 4 * z**2


class LinearModel(nn.Module):

    def forward(self, coordinates):

        return (
            2 * coordinates[:, 0:1]
            + 3 * coordinates[:, 1:2]
            + 4 * coordinates[:, 2:3]
        )


class PhysicsDerivativeTests(unittest.TestCase):

    def setUp(self):

        self.coordinates = torch.tensor(
            [
                [1.0, 2.0, 3.0],
                [2.0, 3.0, 4.0],
            ],
            dtype=torch.float64,
        )

        self.model = PolynomialModel().double()

    def test_first_order_derivatives(self):

        outputs, derivatives = calculate_spatial_derivatives(
            self.model,
            self.coordinates,
        )

        self.assertEqual(outputs.shape, (2, 1))
        self.assertEqual(derivatives.shape, (2, 1, 3))

        expected = torch.tensor(
            [
                [[2.0, 12.0, 24.0]],
                [[4.0, 18.0, 32.0]],
            ],
            dtype=torch.float64,
        )

        self.assertTrue(
            torch.allclose(derivatives, expected)
        )

    def test_second_order_derivatives(self):

        outputs, first, second = (
            calculate_spatial_second_derivatives(
                self.model,
                self.coordinates,
            )
        )

        self.assertEqual(outputs.shape, (2, 1))
        self.assertEqual(first.shape, (2, 1, 3))
        self.assertEqual(second.shape, (2, 1, 3, 3))

        expected = torch.tensor(
            [
                [[
                    [2.0, 0.0, 0.0],
                    [0.0, 6.0, 0.0],
                    [0.0, 0.0, 8.0],
                ]],
                [[
                    [2.0, 0.0, 0.0],
                    [0.0, 6.0, 0.0],
                    [0.0, 0.0, 8.0],
                ]],
            ],
            dtype=torch.float64,
        )

        self.assertTrue(
            torch.allclose(second, expected)
        )

    def test_laplacian(self):

        _, _, second = calculate_spatial_second_derivatives(
            self.model,
            self.coordinates,
        )

        laplacian = calculate_spatial_laplacian(second)

        expected = torch.tensor(
            [[16.0], [16.0]],
            dtype=torch.float64,
        )

        self.assertTrue(
            torch.allclose(laplacian, expected)
        )

    def test_linear_model_second_derivatives(self):

        model = LinearModel().double()

        _, _, second = calculate_spatial_second_derivatives(
            model,
            self.coordinates,
        )

        self.assertTrue(
            torch.allclose(second, torch.zeros_like(second))
        )

    def test_invalid_coordinate_shape(self):

        invalid = torch.rand(5, 2)

        with self.assertRaises(ValueError):
            calculate_spatial_derivatives(
                self.model,
                invalid,
            )

    def test_empty_coordinates(self):

        invalid = torch.empty((0, 3))

        with self.assertRaises(ValueError):
            calculate_spatial_derivatives(
                self.model,
                invalid,
            )

    def test_invalid_laplacian_shape(self):

        invalid = torch.rand(5, 3)

        with self.assertRaises(ValueError):
            calculate_spatial_laplacian(invalid)


if __name__ == "__main__":
    unittest.main()
