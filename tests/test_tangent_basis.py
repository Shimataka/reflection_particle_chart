"""Tests for tangent_basis function."""

import numpy as np
import pytest

from reflection_particle_chart.main import Z_AXIS_REF, tangent_basis


class TestTangentBasis:
    """Test cases for tangent_basis function."""

    def test_basic_orthonormal_properties(self):
        """Test that right and up form an orthonormal basis."""
        v = np.array([1.0, 1.0, 1.0])
        v_unit = v / np.linalg.norm(v)
        right, up = tangent_basis(v_unit)

        # Check normalization
        assert np.isclose(np.linalg.norm(right), 1.0, atol=1e-10)
        assert np.isclose(np.linalg.norm(up), 1.0, atol=1e-10)

        # Check orthogonality to v
        assert np.isclose(np.dot(right, v_unit), 0.0, atol=1e-10)
        assert np.isclose(np.dot(up, v_unit), 0.0, atol=1e-10)

        # Check orthogonality between right and up
        assert np.isclose(np.dot(right, up), 0.0, atol=1e-10)

    def test_right_is_cross_product_direction(self):
        """Test that right is in the direction of cross(z_axis, v)."""
        v = np.array([1.0, 2.0, 3.0])
        v_unit = v / np.linalg.norm(v)
        right, _ = tangent_basis(v_unit)

        # Compute expected direction
        expected_direction = np.cross(Z_AXIS_REF, v_unit)
        expected_direction = expected_direction / np.linalg.norm(expected_direction)

        # Check that right is parallel to expected direction
        dot_product = np.dot(right, expected_direction)
        assert np.isclose(np.abs(dot_product), 1.0, atol=1e-10)

    def test_up_is_cross_product_of_v_and_right(self):
        """Test that up is in the direction of cross(v, right)."""
        v = np.array([1.0, 2.0, 3.0])
        v_unit = v / np.linalg.norm(v)
        right, up = tangent_basis(v_unit)

        # Compute expected direction
        expected_direction = np.cross(v_unit, right)
        expected_direction = expected_direction / np.linalg.norm(expected_direction)

        # Check that up is parallel to expected direction
        dot_product = np.dot(up, expected_direction)
        assert np.isclose(np.abs(dot_product), 1.0, atol=1e-10)

    def test_z_axis_parallel_case(self):
        """Test special case when v is parallel to z-axis."""
        # Positive z-axis
        v_pos = np.array([0.0, 0.0, 1.0])
        right_pos, up_pos = tangent_basis(v_pos)
        assert np.allclose(right_pos, np.array([0.0, 1.0, 0.0]), atol=1e-10)
        assert np.allclose(up_pos, np.array([-1.0, 0.0, 0.0]), atol=1e-10)

        # Negative z-axis
        v_neg = np.array([0.0, 0.0, -1.0])
        right_neg, up_neg = tangent_basis(v_neg)
        assert np.allclose(right_neg, np.array([0.0, 1.0, 0.0]), atol=1e-10)
        assert np.allclose(up_neg, np.array([1.0, 0.0, 0.0]), atol=1e-10)

        # Verify orthonormal properties
        assert np.isclose(np.linalg.norm(right_pos), 1.0, atol=1e-10)
        assert np.isclose(np.linalg.norm(up_pos), 1.0, atol=1e-10)
        assert np.isclose(np.dot(right_pos, up_pos), 0.0, atol=1e-10)
        assert np.isclose(np.dot(right_pos, v_pos), 0.0, atol=1e-10)
        assert np.isclose(np.dot(up_pos, v_pos), 0.0, atol=1e-10)

    def test_various_input_vectors(self):
        """Test with various input vectors."""
        test_vectors = [
            np.array([1.0, 0.0, 0.0]),  # x-axis
            np.array([0.0, 1.0, 0.0]),  # y-axis
            np.array([1.0, 1.0, 0.0]),  # xy-plane
            np.array([1.0, 0.0, 1.0]),  # xz-plane
            np.array([0.0, 1.0, 1.0]),  # yz-plane
            np.array([2.0, 3.0, 4.0]),  # arbitrary vector
            np.array([-1.0, 1.0, -1.0]),  # negative components
        ]

        for v in test_vectors:
            v_unit = v / np.linalg.norm(v)
            right, up = tangent_basis(v_unit)

            # Check normalization
            assert np.isclose(np.linalg.norm(right), 1.0, atol=1e-10), f"Failed for v={v}"
            assert np.isclose(np.linalg.norm(up), 1.0, atol=1e-10), f"Failed for v={v}"

            # Check orthogonality to v
            assert np.isclose(np.dot(right, v_unit), 0.0, atol=1e-10), f"Failed for v={v}"
            assert np.isclose(np.dot(up, v_unit), 0.0, atol=1e-10), f"Failed for v={v}"

            # Check orthogonality between right and up
            assert np.isclose(np.dot(right, up), 0.0, atol=1e-10), f"Failed for v={v}"

    def test_non_normalized_input(self):
        """Test that function normalizes input vector."""
        v = np.array([2.0, 4.0, 6.0])  # Not normalized
        right, up = tangent_basis(v)

        v_unit = v / np.linalg.norm(v)
        right_expected, up_expected = tangent_basis(v_unit)

        # Results should be the same
        assert np.allclose(right, right_expected, atol=1e-10)
        assert np.allclose(up, up_expected, atol=1e-10)

    def test_zero_vector_raises_error(self):
        """Test that zero vector raises ValueError."""
        v = np.array([0.0, 0.0, 0.0])
        with pytest.raises(ValueError, match="too small"):
            tangent_basis(v)

    def test_very_small_vector_raises_error(self):
        """Test that very small vector raises ValueError."""
        v = np.array([1e-15, 1e-15, 1e-15])
        with pytest.raises(ValueError, match="too small"):
            tangent_basis(v)

    def test_custom_eps_parameter(self):
        """Test that custom eps parameter works."""
        v = np.array([1.0, 1.0, 1.0])
        v_unit = v / np.linalg.norm(v)

        # Should work with default eps
        right1, up1 = tangent_basis(v_unit)

        # Should work with custom eps
        right2, up2 = tangent_basis(v_unit, eps=1e-6)

        # Results should be the same
        assert np.allclose(right1, right2, atol=1e-10)
        assert np.allclose(up1, up2, atol=1e-10)

    def test_right_handed_coordinate_system(self):
        """Test that (right, up, v) forms a right-handed coordinate system."""
        v = np.array([1.0, 2.0, 3.0])
        v_unit = v / np.linalg.norm(v)
        right, up = tangent_basis(v_unit)

        # In a right-handed system: right ✕ up should equal v (up to sign)
        cross_product = np.cross(right, up)
        dot_with_v = np.dot(cross_product, v_unit)

        # Should be either +1 or -1 (depending on convention)
        assert np.isclose(np.abs(dot_with_v), 1.0, atol=1e-10)
