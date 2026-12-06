"""Explicit finite volume calculus, similar to OpenFOAM's ``fvc`` namespace.

The functions evaluate discrete operators for given cell and boundary face
values, nothing is assembled into a matrix.

Face arrays have length ``mesh.n_faces`` and follow the mesh face order.
Boundary face arrays have length ``mesh.n_boundary_faces``.
"""

import numpy as np

from mpchi_p16._types import FloatArray
from mpchi_p16.mesh.mesh import Mesh


def _owner_and_neighbour_distances(mesh: Mesh) -> tuple[FloatArray, FloatArray]:
    """Distances from owner and neighbour centres to internal face centres."""
    internal = mesh.internal_faces
    face_centres = mesh.face_centres[internal]
    d_owner = np.linalg.norm(
        face_centres - mesh.cell_centres[mesh.owner[internal]], axis=1
    )
    d_neighbour = np.linalg.norm(
        mesh.cell_centres[mesh.neighbour] - face_centres, axis=1
    )
    return d_owner, d_neighbour


def interpolate_linear(
    mesh: Mesh, cell_values: FloatArray, boundary_values: FloatArray
) -> FloatArray:
    """Distance-weighted linear interpolation to faces.

    Args:
        mesh: The mesh.
        cell_values: Values in cells, shape ``(n_cells,)``.
        boundary_values: Values on boundary faces, shape
            ``(n_boundary_faces,)``.

    Returns:
        Values on all faces, shape ``(n_faces,)``.
    """
    d_owner, d_neighbour = _owner_and_neighbour_distances(mesh)
    weight = d_neighbour / (d_owner + d_neighbour)
    owner = cell_values[mesh.owner[mesh.internal_faces]]
    neighbour = cell_values[mesh.neighbour]
    return np.concatenate(
        [weight * owner + (1 - weight) * neighbour, boundary_values]
    )


def sn_grad(
    mesh: Mesh,
    cell_values: FloatArray,
    boundary_values: FloatArray,
) -> FloatArray:
    """Face normal gradient along the face area vector.

    ``(X_N - X_P) / |d|`` on internal faces and ``(X_b - XP) / |d|`` on
    boundary faces, where ``d`` is :attr:`Mesh.deltas`. Exact for linear
    fields on orthogonal meshes, no non-orthogonal correction is applied.

    Returns:
        Normal gradients on all faces, shape ``(n_faces,)``.
    """
    other = np.concatenate([cell_values[mesh.neighbour], boundary_values])
    delta = np.linalg.norm(mesh.deltas, axis=1)
    return np.asarray(
        (other - cell_values[mesh.owner]) / delta, dtype=np.float64
    )


def diffusive_flux(
    mesh: Mesh,
    gamma_faces: FloatArray,
    cell_values: FloatArray,
    boundary_values: FloatArray,
) -> FloatArray:
    """Face integral of ``gamma * grad(X)`` along each area vector.

    ``F_f = gamma_f * |S_f| * snGrad(X)_f``. Area vectors point from owner
    to neighbour and out of the domain, so on a boundary face ``-F_f`` is
    the rate at which the transported quantity leaves the domain.

    Args:
        mesh: The mesh.
        gamma_faces: Diffusivity on all faces, shape ``(n_faces,)``.
        cell_values: Values in cells, shape ``(n_cells,)``.
        boundary_values: Values on boundary faces, shape
            ``(n_boundary_faces,)``.

    Returns:
        Face fluxes, shape ``(n_faces,)``.
    """
    return np.asarray(
        gamma_faces
        * mesh.face_area_magnitudes
        * sn_grad(mesh, cell_values, boundary_values),
        dtype=np.float64,
    )


def surface_sum(mesh: Mesh, face_values: FloatArray) -> FloatArray:
    """Sums a face quantity over the faces of every cell.

    Each face value counts positively for its owner and negatively for its
    neighbour, i.e. the face value is taken as outward from the owner.

    Args:
        mesh: The mesh.
        face_values: Values on all faces, shape ``(n_faces,)``.

    Retuns:
        Per-cell sums, shape ``(n_cells,)``.
    """
    result = np.zeros(mesh.n_cells)
    np.add.at(result, mesh.owner, face_values)
    np.subtract.at(result, mesh.neighbour, face_values[mesh.internal_faces])
    return result


def laplacian(
    mesh: Mesh,
    gamma_faces: FloatArray,
    cell_values: FloatArray,
    boundary_values: FloatArray,
) -> FloatArray:
    """Cell average of ``div(gamma * grad(X))``.

    Computed using the divergence theorem which turns the volume integral
    into a sum of face fluxes.

    Args:
        mesh: The mesh.
        gamma_faces: Diffusivity on all faces, shape ``(n_faces,)``.
        cell_values: Values in cells, shape ``(n_cells,)``.
        boundary_values: Values on boundary faces, shape
            ``(n_boundary_faces,)``.

    Returns:
        Per-cell values, shape ``(n_cells,)``.
    """
    fluxes = diffusive_flux(mesh, gamma_faces, cell_values, boundary_values)
    return surface_sum(mesh, fluxes) / mesh.cell_volumes
