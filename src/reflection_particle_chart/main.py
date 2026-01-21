"""Main module for the reflection particle chart"""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from numpy.typing import NDArray

# Constants
DEFAULT_EPS = 1e-12
Z_AXIS_REF = np.array([0.0, 0.0, 1.0])


def tangent_basis(
    v: NDArray[np.floating],
    *,
    eps: float = DEFAULT_EPS,
) -> tuple[NDArray[np.floating], NDArray[np.floating]]:
    """Compute the tangent basis for a normalized vector.

    Creates an orthonormal basis (right, up) in the plane perpendicular to v.
    The basis is chosen such that 'right' is perpendicular to both v and the z-axis.

    Args:
        v: Normalized 3D vector (shape: (3,))
        eps: Small value to avoid division by zero

    Returns:
        tuple[NDArray, NDArray]: Orthonormal tangent basis vectors (right, up)

    Raises:
        ValueError: If v is degenerate (zero or parallel to reference axes)
    """
    v = np.asarray(v, dtype=float).reshape(3)
    v_norm = np.linalg.norm(v)
    if v_norm < eps:
        msg = "Input vector is too small (near zero)"
        raise ValueError(msg)
    v_unit = v / v_norm

    # Check if v is parallel to z-axis
    dot_with_z = np.dot(v_unit, Z_AXIS_REF)
    if dot_with_z > 1 - eps:
        right = np.array([0.0, 1.0, 0.0])
        up = np.array([-1.0, 0.0, 0.0])
        return right, up
    if dot_with_z < -1 + eps:
        right = np.array([0.0, 1.0, 0.0])
        up = np.array([1.0, 0.0, 0.0])
        return right, up

    # Compute right vector as cross product of z-axis and v
    right = np.cross(Z_AXIS_REF, v_unit)
    right_norm = np.linalg.norm(right)
    if right_norm < eps:
        msg = "Vector is parallel to z-axis (right vector is undefined)"
        raise ValueError(msg)
    right = right / right_norm

    # Compute up vector as cross product of v and right
    up = np.cross(v_unit, right)
    up_norm = np.linalg.norm(up)
    if up_norm < eps:
        msg = "Failed to compute up vector (degenerate case)"
        raise ValueError(msg)
    up = up / up_norm

    return right, up


def spherical_projection_angles(
    u_vectors: NDArray[np.floating],
    v_ref: NDArray[np.floating],
    *,
    degrees: bool = True,
    eps: float = DEFAULT_EPS,
) -> tuple[NDArray[np.floating], NDArray[np.floating]]:
    """Compute spherical projection angles for vectors relative to a reference vector.

    Projects vectors u_vectors onto a sphere centered at the reference vector v_ref.
    Returns polar angle (alpha) and azimuthal angle (phi).

    Args:
        u_vectors: Array of 3D vectors (shape: (N, 3) or (3,))
        v_ref: Reference 3D vector (shape: (3,))
        degrees: If True, return angles in degrees; otherwise in radians
        eps: Small value to avoid division by zero

    Returns:
        tuple[NDArray, NDArray]: (alpha, phi) where:
            - alpha: Polar angle from reference vector (0-180° or 0-π)
            - phi: Azimuthal angle around reference vector (0-360° or 0-2π)
    """
    u = np.atleast_2d(u_vectors).astype(float)
    norms_u = np.linalg.norm(u, axis=1)

    v = np.asarray(v_ref, dtype=float).reshape(3)
    norm_v = np.linalg.norm(v)
    if norm_v < eps:
        msg = "Reference vector is too small (near zero)"
        raise ValueError(msg)
    v_unit = v / norm_v

    right, up = tangent_basis(v_unit, eps=eps)

    # Compute polar angle (alpha): angle between u and v_ref
    dots = u @ v_unit
    cosvals = dots / np.maximum(norms_u, eps)
    cosvals = np.clip(cosvals, -1, 1)
    alpha = np.arccos(cosvals)

    # Compute azimuthal angle (phi): angle in the plane perpendicular to v_ref
    x = u @ up
    y = u @ right
    phi = np.arctan2(y, x)
    phi = np.mod(phi, 2 * np.pi)

    if degrees:
        alpha = np.rad2deg(alpha)
        phi = np.rad2deg(phi)

    return alpha, phi


def plot_ideal_reflector_centered_radar_chart(
    u_vectors: NDArray[np.floating],
    v_ref: NDArray[np.floating],
    *,
    labels: list[str] | None = None,
    cmap: str = "viridis",
    figsize: tuple[float, float] = (10, 10),
    show_colorbar: bool = True,
    title: str | None = None,
    eps: float = DEFAULT_EPS,
) -> tuple[Figure, Axes]:
    """Plot a radar chart showing particle reflection vectors relative to ideal reflection.

    Visualizes actual reflection vectors u_vectors relative to the ideal reflection vector v_ref
    on a polar plot, where the screen is represented as a sphere centered at v_ref.

    Args:
        u_vectors: Array of actual reflection vectors (shape: (N, 3))
        v_ref: Ideal reflection reference vector (shape: (3,))
        labels: Optional labels for each vector. If None, uses "1", "2", ...
        cmap: Colormap name for velocity magnitude coloring
        figsize: Figure size (width, height) in inches
        show_colorbar: Whether to display the colorbar
        title: Optional plot title
        eps: Small value for numerical stability

    Returns:
        tuple[Figure, Axes]: Matplotlib figure and axes objects

    Examples:
        >>> plot_ideal_reflector_centered_radar_chart(u_vectors, v_ref)
        >>> plot_ideal_reflector_centered_radar_chart(u_vectors, v_ref, labels=["v1", "v2"])
        >>> plot_ideal_reflector_centered_radar_chart(u_vectors, v_ref, cmap="plasma")
    """
    u = np.atleast_2d(u_vectors).astype(float)
    norms_u = np.linalg.norm(u, axis=1)
    num_vectors = u.shape[0]

    alpha, phi = spherical_projection_angles(
        u_vectors,
        v_ref,
        degrees=True,
        eps=eps,
    )

    fig, ax = plt.subplots(
        figsize=figsize,
        subplot_kw={"projection": "polar"},
    )

    # Configure polar plot axes
    ax.set_theta_direction(-1)  # ty: ignore[unresolved-attribute]
    ax.set_theta_zero_location("N")  # ty: ignore[unresolved-attribute]
    ax.set_ylim(0, 180)
    ax.set_yticks(np.arange(0, 180 + 30, 30))
    ax.set_yticklabels([f"{s:>3d}°" for s in np.arange(0, 180 + 30, 30)])
    ax.set_rlabel_position(180)  # ty: ignore[unresolved-attribute]

    # Plot scatter points colored by velocity magnitude
    norm = plt.Normalize(0, np.max(norms_u))
    colors = plt.get_cmap(cmap)(norm(norms_u))
    ax.scatter(
        phi,
        alpha,
        c=colors,
        s=50,
        edgecolors="k",
        zorder=3,
    )

    # Add labels
    if labels is None:
        labels = [str(i + 1) for i in range(num_vectors)]
    for i, label in enumerate(labels):
        r = alpha[i]
        offset = 6 if r > 20 else 3
        ax.text(
            phi[i],
            r + offset,
            label,
            fontsize=9,
            ha="center",
            va="center",
        )

    # Add colorbar
    if show_colorbar:
        sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
        sm.set_array([])
        cbar = fig.colorbar(
            sm,
            ax=ax,
            orientation="horizontal",
            pad=0.05,
            aspect=30,
        )
        cbar.set_label("velocity magnitude", fontsize=12)

    if title is not None:
        ax.set_title(title, va="center")

    fig.tight_layout()
    return fig, ax


# Backward compatibility alias
plot_ideal_reflector_centered_rader_chart = plot_ideal_reflector_centered_radar_chart


if __name__ == "__main__":
    rng = np.random.default_rng(seed=42)
    N = 3
    u_velocity_max = 1.0
    u_vectors = rng.uniform(-u_velocity_max, u_velocity_max, (N, 3))
    v0 = 1.0
    for incident_angle in range(30, 60, 10):
        v_ref = np.array(
            [
                v0 * np.sin(np.radians(incident_angle)),
                0,
                v0 * np.cos(np.radians(incident_angle)),
            ],
        )
        plot_ideal_reflector_centered_radar_chart(u_vectors, v_ref)
        plt.show()
