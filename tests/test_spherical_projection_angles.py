"""Tests for spherical_projection_angles function."""

import numpy as np
import pytest

from reflection_particle_chart.main import spherical_projection_angles, tangent_basis


class TestSphericalProjectionAngles:
    """Test cases for spherical_projection_angles function."""

    def test_alpha_parallel_vectors(self):
        """Test that alpha is 0 when u is parallel to v_ref."""
        v_ref = np.array([1.0, 0.0, 0.0])
        u = np.array([2.0, 0.0, 0.0])  # Same direction, different magnitude

        alpha, _ = spherical_projection_angles(u, v_ref, degrees=True)

        assert np.isclose(alpha, 0.0, atol=1e-10)
        # phi is undefined for parallel vectors, but should be computed

    def test_alpha_antiparallel_vectors(self):
        """Test that alpha is 180 when u is opposite to v_ref."""
        v_ref = np.array([1.0, 0.0, 0.0])
        u = np.array([-1.0, 0.0, 0.0])  # Opposite direction

        alpha, _ = spherical_projection_angles(u, v_ref, degrees=True)

        assert np.isclose(alpha, 180.0, atol=1e-10)

    def test_alpha_perpendicular_vectors(self):
        """Test that alpha is 90 when u is perpendicular to v_ref."""
        v_ref = np.array([1.0, 0.0, 0.0])
        u = np.array([0.0, 1.0, 0.0])  # Perpendicular

        alpha, _ = spherical_projection_angles(u, v_ref, degrees=True)

        assert np.isclose(alpha, 90.0, atol=1e-10)

    def test_alpha_45_degree_angle(self):
        """Test alpha for 45-degree angle between vectors."""
        v_ref = np.array([1.0, 0.0, 0.0])
        # Create vector at 45 degrees: normalize([1, 1, 0])
        u = np.array([1.0, 1.0, 0.0])

        alpha, _ = spherical_projection_angles(u, v_ref, degrees=True)

        assert np.isclose(alpha, 45.0, atol=1e-10)

    def test_phi_angle_calculation_with_positive_z_axis(self):
        """Test phi angle calculation in the plane perpendicular to v_ref."""
        v_ref = np.array([0.0, 0.0, 1.0])  # +z-axis
        # [CAUTION] the reflection vector with +z-axis makes vector frames, -x-axis and +y-axis

        # Vector in +x-direction (phi should be 180)
        u_x = np.array([1.0, 0.0, 0.0])
        alpha_x, phi_x = spherical_projection_angles(u_x, v_ref, degrees=True)
        assert np.isclose(alpha_x, 90.0, atol=1e-10)
        assert np.isclose(phi_x, 180.0, atol=1e-10)

        # Vector in +y-direction (phi should be 90)
        u_y = np.array([0.0, 1.0, 0.0])
        alpha_y, phi_y = spherical_projection_angles(u_y, v_ref, degrees=True)
        assert np.isclose(alpha_y, 90.0, atol=1e-10)
        assert np.isclose(phi_y, 90.0, atol=1e-10)

        # Vector in -x-direction (phi should be 0)
        u_neg_x = np.array([-1.0, 0.0, 0.0])
        alpha_neg_x, phi_neg_x = spherical_projection_angles(u_neg_x, v_ref, degrees=True)
        assert np.isclose(alpha_neg_x, 90.0, atol=1e-10)
        assert np.isclose(phi_neg_x, 0.0, atol=1e-10) or np.isclose(phi_neg_x, 360.0, atol=1e-10)

        # Vector in -y-direction (phi should be 270)
        u_neg_y = np.array([0.0, -1.0, 0.0])
        alpha_neg_y, phi_neg_y = spherical_projection_angles(u_neg_y, v_ref, degrees=True)
        assert np.isclose(alpha_neg_y, 90.0, atol=1e-10)
        assert np.isclose(phi_neg_y, 270.0, atol=1e-10)

    def test_phi_angle_calculation_with_negative_z_axis(self):
        """Test phi angle calculation in the plane perpendicular to v_ref."""
        v_ref = np.array([0.0, 0.0, -1.0])  # -z-axis
        # [CAUTION] the reflection vector with -z-axis makes vector frames, +x-axis and +y-axis

        # Vector in +x-direction (phi should be 0)
        u_x = np.array([1.0, 0.0, 0.0])
        alpha_x, phi_x = spherical_projection_angles(u_x, v_ref, degrees=True)
        assert np.isclose(alpha_x, 90.0, atol=1e-10)
        assert np.isclose(phi_x, 0.0, atol=1e-10) or np.isclose(phi_x, 360.0, atol=1e-10)

        # Vector in +y-direction (phi should be 90)
        u_y = np.array([0.0, 1.0, 0.0])
        alpha_y, phi_y = spherical_projection_angles(u_y, v_ref, degrees=True)
        assert np.isclose(alpha_y, 90.0, atol=1e-10)
        assert np.isclose(phi_y, 90.0, atol=1e-10)

        # Vector in -x-direction (phi should be 180)
        u_neg_x = np.array([-1.0, 0.0, 0.0])
        alpha_neg_x, phi_neg_x = spherical_projection_angles(u_neg_x, v_ref, degrees=True)
        assert np.isclose(alpha_neg_x, 90.0, atol=1e-10)
        assert np.isclose(phi_neg_x, 180.0, atol=1e-10)

        # Vector in -y-direction (phi should be 270)
        u_neg_y = np.array([0.0, -1.0, 0.0])
        alpha_neg_y, phi_neg_y = spherical_projection_angles(u_neg_y, v_ref, degrees=True)
        assert np.isclose(alpha_neg_y, 90.0, atol=1e-10)
        assert np.isclose(phi_neg_y, 270.0, atol=1e-10)

    def test_phi_45_degree_azimuth(self):
        """Test phi for 45-degree azimuth angle."""
        v_ref = np.array([0.0, 0.0, 1.0])  # z-axis
        # Vector at 45 degrees in xy-plane
        u = np.array([1.0, 1.0, 0.0])

        alpha, phi = spherical_projection_angles(u, v_ref, degrees=True)

        assert np.isclose(alpha, 90.0, atol=1e-10)
        assert np.isclose(phi, 135.0, atol=1e-10)

    def test_degrees_vs_radians(self):
        """Test that degrees and radians options work correctly."""
        v_ref = np.array([1.0, 0.0, 0.0])
        u = np.array([0.0, 1.0, 0.0])

        alpha_deg, phi_deg = spherical_projection_angles(u, v_ref, degrees=True)
        alpha_rad, phi_rad = spherical_projection_angles(u, v_ref, degrees=False)

        assert np.isclose(alpha_deg, np.rad2deg(alpha_rad), atol=1e-10)
        assert np.isclose(phi_deg, np.rad2deg(phi_rad), atol=1e-10)

    def test_multiple_vectors(self):
        """Test that function handles multiple vectors correctly."""
        v_ref = np.array([0.0, 0.0, 1.0])
        u_vectors = np.array(
            [
                [-1.0, 0.0, 0.0],  # phi = 0
                [0.0, 1.0, 0.0],  # phi = 90
                [1.0, 0.0, 0.0],  # phi = 180
                [0.0, -1.0, 0.0],  # phi = 270
            ],
        )

        alpha, phi = spherical_projection_angles(u_vectors, v_ref, degrees=True)

        assert alpha.shape == (4,)
        assert phi.shape == (4,)
        assert np.allclose(alpha, 90.0, atol=1e-10)
        assert np.isclose(phi[0], 0.0, atol=1e-10) or np.isclose(phi[0], 360.0, atol=1e-10)
        assert np.isclose(phi[1], 90.0, atol=1e-10)
        assert np.isclose(phi[2], 180.0, atol=1e-10)
        assert np.isclose(phi[3], 270.0, atol=1e-10)

    def test_single_vector_input(self):
        """Test that function handles single vector (not 2D array) correctly."""
        v_ref = np.array([1.0, 0.0, 0.0])
        u = np.array([0.0, 1.0, 0.0])  # 1D array

        alpha, phi = spherical_projection_angles(u, v_ref, degrees=True)

        assert alpha.shape == (1,)
        assert phi.shape == (1,)
        assert np.isclose(alpha[0], 90.0, atol=1e-10)

    def test_alpha_cosine_formula(self):
        """Test alpha using cosine formula: alpha = arccos((u·v_ref) / (|u||v_ref|))."""
        v_ref = np.array([1.0, 0.0, 0.0])
        u = np.array([1.0, 1.0, 1.0])

        alpha, _ = spherical_projection_angles(u, v_ref, degrees=False)

        # Manual calculation
        u_unit = u / np.linalg.norm(u)
        v_ref_unit = v_ref / np.linalg.norm(v_ref)
        expected_alpha = np.arccos(np.clip(np.dot(u_unit, v_ref_unit), -1, 1))

        assert np.isclose(alpha[0], expected_alpha, atol=1e-10)

    def test_phi_arctan2_formula(self):
        """Test phi using arctan2 formula in the tangent plane."""
        v_ref = np.array([0.0, 0.0, -1.0])

        # Test various angles
        angles = [0, 45, 90, 135, 180, 225, 270, 315]
        for angle_deg in angles:
            angle_rad = np.radians(angle_deg)
            u = np.array([np.cos(angle_rad), np.sin(angle_rad), 0.0])

            alpha, phi = spherical_projection_angles(u, v_ref, degrees=True)

            assert np.isclose(alpha[0], 90.0, atol=1e-10)
            # phi should match the input angle (modulo 360)
            expected_phi = angle_deg if angle_deg >= 0 else angle_deg + 360
            assert np.isclose(phi[0], expected_phi, atol=1e-10)

    def test_phi_range_0_to_360(self):
        """Test that phi is always in range [0, 360) degrees."""
        v_ref = np.array([0.0, 0.0, 1.0])
        u_vectors = np.array(
            [
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [-1.0, 0.0, 0.0],
                [0.0, -1.0, 0.0],
                [1.0, 1.0, 0.0],
                [-1.0, 1.0, 0.0],
                [-1.0, -1.0, 0.0],
                [1.0, -1.0, 0.0],
            ],
        )

        _, phi = spherical_projection_angles(u_vectors, v_ref, degrees=True)

        assert np.all(phi >= 0)
        assert np.all(phi < 360)

    def test_alpha_range_0_to_180(self):
        """Test that alpha is always in range [0, 180] degrees."""
        v_ref = np.array([1.0, 0.0, 0.0])
        u_vectors = np.array(
            [
                [1.0, 0.0, 0.0],  # alpha = 0
                [0.0, 1.0, 0.0],  # alpha = 90
                [-1.0, 0.0, 0.0],  # alpha = 180
                [1.0, 1.0, 0.0],  # alpha = 45
                [1.0, 0.0, 1.0],  # alpha = 45
            ],
        )

        alpha, _ = spherical_projection_angles(u_vectors, v_ref, degrees=True)

        assert np.all(alpha >= 0)
        assert np.all(alpha <= 180)

    def test_zero_reference_vector_raises_error(self):
        """Test that zero reference vector raises ValueError."""
        v_ref = np.array([0.0, 0.0, 0.0])
        u = np.array([1.0, 0.0, 0.0])

        with pytest.raises(ValueError, match="too small"):
            spherical_projection_angles(u, v_ref)

    def test_non_normalized_vectors(self):
        """Test that function works with non-normalized vectors."""
        v_ref = np.array([2.0, 0.0, 0.0])  # Not normalized
        u = np.array([0.0, 3.0, 0.0])  # Not normalized

        alpha, _ = spherical_projection_angles(u, v_ref, degrees=True)

        # Should still give correct angle (90 degrees)
        assert np.isclose(alpha[0], 90.0, atol=1e-10)

    def test_arbitrary_reference_vector(self):
        """Test with arbitrary reference vector."""
        v_ref = np.array([1.0, 1.0, 1.0])
        v_ref_unit = v_ref / np.linalg.norm(v_ref)

        # Vector parallel to v_ref
        u_parallel = 2.0 * v_ref
        alpha_parallel, _ = spherical_projection_angles(u_parallel, v_ref, degrees=True)
        assert np.isclose(alpha_parallel[0], 0.0, atol=1e-10)

        # Vector perpendicular to v_ref (in xy-plane)
        u_perp = np.array([1.0, -1.0, 0.0])
        # Check that it's actually perpendicular
        assert np.isclose(np.dot(u_perp, v_ref_unit), 0.0, atol=1e-10)
        alpha_perp, _ = spherical_projection_angles(u_perp, v_ref, degrees=True)
        assert np.isclose(alpha_perp[0], 90.0, atol=1e-10)

    def test_phi_consistency_with_tangent_basis(self):
        """Test that phi is consistent with tangent_basis computation."""
        v_ref = np.array([0.0, 0.0, 1.0])
        u = np.array([1.0, 1.0, 0.0])

        _, phi = spherical_projection_angles(u, v_ref, degrees=False)

        right, up = tangent_basis(v_ref / np.linalg.norm(v_ref))
        u_unit = u / np.linalg.norm(u)
        x = np.dot(u_unit, up)
        y = np.dot(u_unit, right)
        expected_phi = np.arctan2(y, x)
        expected_phi = np.mod(expected_phi, 2 * np.pi)

        assert np.isclose(phi[0], expected_phi, atol=1e-10)

    def test_alpha_values_with_various_reflection_vectors(self):
        """Test that alpha values are correct with various reflection vectors."""
        for angle in range(0, 90, 5):
            u = np.array(
                [np.sin(np.radians(angle)), 0.0, np.cos(np.radians(angle))],
            )
            v_ref = np.array([np.sin(np.radians(angle)), 0.0, np.cos(np.radians(angle))])
            alpha, _ = spherical_projection_angles(u, v_ref, degrees=True)
            assert np.allclose(alpha, 0.0, atol=1e-10)

    def test_phi_values_with_various_reflection_vectors(self):
        """Test that phi values are correct with various reflection vectors."""
        for angle in range(0, 90, 5):
            u = np.array(
                [np.sin(np.radians(angle)), 1.0, np.cos(np.radians(angle))],
            )
            v_ref = np.array([np.sin(np.radians(angle)), 1.0, np.cos(np.radians(angle))])
            _, phi = spherical_projection_angles(u, v_ref, degrees=True)
            assert np.all(phi >= 0)
            assert np.all(phi <= 180)
