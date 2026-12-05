"""Mesh quality checks, a tiny analogue of OpenFOAM's ``checkMesh``."""

import dataclasses

import numpy as np

from mpchi_p16.mesh.mesh import Mesh


class MeshError(ValueError):
    """Raises when a mesh fails its quality checks."""


@dataclasses.dataclass(frozen=True)
class MeshCheck:
    """Result of :func:`check_mesh`.

    Attributes:
        errors: Descriptions of all failed checks, empty for a valid mesh.
        min_volume: Smallest cell volume.
        max_non_ortho: Larges angle between a face area vector and the owner
            neighbour vector over internal faces, in degrees.
        max_cell_opennness: Largest relative sum of outward face area vectors
            over a cell. Zero for closed cells.
    """

    errors: tuple[str, ...]
    min_volume: float
    max_non_ortho: float
    max_cell_openness: float

    @property
    def ok(self) -> bool:
        """Whether the mesh passed all checks."""
        return not self.errors

    @property
    def raise_if_failed(self) -> None:
        """Raises :class:`MeshError` listing all failed checks."""
        if self.errors:
            raise MeshError("Mesh check failed:\n " + "\n ".join(self.errors))


def check_mesh(mesh: Mesh, tol: float = 1e-10) -> MeshCheck:
    """Checks face ordering, closedness, volumes and orthogonality.

    Args:
        mesh: The mesh to check.
        tol: Relative tolerance of the closedness checks.

    Returns:
        A summary of the checks.
    """
    errors: list[str] = []
    internal = mesh.internal_faces
    owner, neighbour = mesh.owner[internal], mesh.neighbour

    # Topology checks
    if np.any(owner >= neighbour):
        n_bad = int(np.count_nonzero(owner >= neighbour))
        errors.append(f"{n_bad} internal faces have owner >= neighbour.")
    pairs = owner * mesh.n_cells + neighbour
    if np.any(np.diff(pairs) < 0):
        errors.append("Internal faces are not in upper-triangular order.")
    if np.unique(pairs).size != pairs.size:
        errors.append("Some cell pairs share more than one face.")

    # Geometry checks
    if np.any(mesh.face_area_magntudes <= 0.0):
        errors.append("Some faces have zero area.")
    volumes = mesh.cell_volumes
    min_volume = float(volumes.min())
    if min_volume <= 0.0:
        errors.append(f"Non-positive cell volume: {min_volume:g}.")

    # Closedness checks
    sf, mag_sf = mesh.face_areas, mesh.face_area_magntudes
    net = np.zeros((mesh.n_cells, mesh.dim))
    np.add.at(net, mesh.owner, sf)
    np.subtract.at(net, neighbour, sf[internal])
    total = np.zeros(mesh.n_cells)
    np.add.at(total, mesh.owner, mag_sf)
    np.add.at(total, neighbour, mag_sf[internal])
    openness = np.linalg.norm(net, axis=1) / total
    max_openness = float(openness.max())
    if max_openness > tol:
        errors.append(f"Open cells, max relative openness {max_openness:g}.")

    boundary_net = np.linalg.norm(sf[mesh.boundary_faces].sum(axis=0))
    boundary_total = mag_sf[mesh.boundary_faces].sum()
    if boundary_total > 0.0 and boundary_net / boundary_total > tol:
        errors.append("The boundary is not closed.")

    # Non-orthogonality checks
    if mesh.n_internal_faces:
        d = mesh.deltas[internal]
        cosine = np.sum(sf[internal] * d, axis=1) / (
            mag_sf[internal] * np.linalg.norm(d, axis=1)
        )
        angles = np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0)))
        max_non_ortho = float(angles.max())
    else:
        max_non_ortho = 0.0
    if max_non_ortho >= 90.0:
        errors.append(
            f"Severely non-orthogonal faces: {max_non_ortho:.1f} deg."
        )

    return MeshCheck(tuple(errors), min_volume, max_non_ortho, max_openness)
