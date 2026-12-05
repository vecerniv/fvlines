"""Finite volume mesh in OpenFOAM-style owner/neighbour collocation.

The mesh stores only topology:

* ``points``: point coordinates, shape ``(n_points, dim)``.
* ``faces``: point indices of every face, shape ``(n_faces, dim)``.
* ``owner``: owner cell of every face, shape ``(n_faces,)``.
* ``neighbour``: neighbour cell of every internal face, shape
    ``(n_internal_faces)``.
* ``patches``: named, contiguous blocks of boundary faces.

Internal faces come first, followed by boundary faces patch by patch.
Geometry is derived from the topology on first access and cached.

Lower-dimensional meshes assume a unit extent in the missing directions.
In 1D, face areas are 1 and cell volumes are lengths. In 2D, face areas are
edge lengths and cell columes are polygon areas.
"""

import dataclasses
import functools

import numpy as np

from mpchi_p16._types import FloatArray
from mpchi_p16._types import IntArray
from mpchi_p16.mesh.patch import Patch


def _frozen(array: np.ndarray) -> np.ndarray:
    """Marks an array read-only and returns it."""
    array.setflags(write=False)
    return array


@dataclasses.dataclass(frozen=True, eq=False)
class Mesh:
    """Imutable 1D or 2D finite volume mesh.

    Attributes:
        points: Point coordinates, shape ``(n_points, dim)``.
        faces: Point indices of every face, shape ``(n_faces, dim)``.
        owner: Owner cell of every face, shape ``(n_faces,)``.
        neighbour: Neighbour cell of every internal face.
        patches: Boundary patches, ordered by their first face.
    """

    points: FloatArray
    faces: IntArray
    owner: IntArray
    neighbour: IntArray
    patches: tuple[Patch, ...]

    def __post_init__(self) -> None:
        points = np.array(self.points, dtype=np.float64)
        if points.ndim == 1:
            points = points[:, np.newaxis]

        faces = np.array(self.faces, dtype=np.int64)
        if faces.ndim == 1:
            faces = faces[:, np.newaxis]

        owner = np.array(self.owner, dtype=np.int64)
        neighbour = np.array(self.neighbour, dtype=np.int64)

        object.__setattr__(self, "points", _frozen(points))
        object.__setattr__(self, "faces", _frozen(faces))
        object.__setattr__(self, "owner", _frozen(owner))
        object.__setattr__(self, "neighbour", _frozen(neighbour))
        object.__setattr__(self, "patches", tuple(self.patches))

        self._validate()

    # Validation --------------------------------------------------------------

    def _validate(self) -> None:
        """Checks array shapes, index ranges and patch layout."""
        if self.points.ndim != 2 or self.dim not in (1, 2):
            raise ValueError(
                f"points must have shape (n_points, 1|2), got"
                f" {self.points.shape}"
            )

        if self.faces.shape != (self.n_faces, self.dim):
            raise ValueError(
                f"faces must have shape (n_faces, {self.dim}) in {self.dim}D,"
                f" got {self.faces.shape}."
            )
        if self.faces.size and (
            self.faces.min() < 0 or self.faces.max() >= self.n_points
        ):
            raise ValueError("faces reference non-existent points.")

        if self.owner.shape != (self.n_faces,):
            raise ValueError(
                f"owner must have shape ({self.n_faces},), got"
                f" {self.owner.shape}."
            )
        if self.owner.size and self.owner.min() < 0:
            raise ValueError("owner contains negative cell indices.")

        if self.neighbour.ndim != 1 or self.n_internal_faces > self.n_faces:
            raise ValueError("neighbour must be 1D and not longer than owner.")
        if self.neighbour.size and self.neighbour.min() < 0:
            raise ValueError("neighbour contains negative cell indices.")

        face_count = np.bincount(
            np.concatenate([self.owner, self.neighbour]),
            minlength=self.n_cells,
        )
        if np.any(face_count == 0):
            raise ValueError("Some cells have no faces.")

        self._validate_patches()

    def _validate_patches(self) -> None:
        """Checks that the patches tile the boundary faces exactly."""
        names = [patch.name for patch in self.patches]
        if len(set(names)) != len(names):
            raise ValueError(f"Patch names must be unique, got {names}.")

        expected_start = self.n_internal_faces
        for patch in self.patches:
            if patch.start != expected_start:
                raise ValueError(
                    f"Patch '{patch.name}' starts at face {patch.start}, but"
                    f" {expected_start} was expected. Patches must be"
                    " contiguous and follow internal faces."
                )
            expected_start = patch.stop

        if expected_start != self.n_faces:
            raise ValueError(
                f"Patches cover faces up to {expected_start}, but the mesh"
                f" has {self.n_faces} faces."
            )

    # Size and lookup ---------------------------------------------------------

    @property
    def dim(self) -> int:
        """Spatial dimension of the mesh."""
        return int(self.points.shape[1])

    @property
    def n_points(self) -> int:
        """Number of points."""
        return int(self.points.shape[0])

    @property
    def n_faces(self) -> int:
        """Total number of faces."""
        return int(self.owner.shape[0])

    @property
    def n_internal_faces(self) -> int:
        """Number of internal faces."""
        return int(self.neighbour.shape[0])

    @property
    def n_boundary_faces(self) -> int:
        """Number of boundary faces."""
        return self.n_faces - self.n_internal_faces

    @functools.cached_property
    def n_cells(self) -> int:
        """Number of finite volume cells."""
        n_owner = int(self.owner.max()) + 1 if self.owner.size else 0
        n_neighbour = (
            int(self.neighbour.max()) + 1 if self.neighbour.size else 0
        )
        return max(n_owner, n_neighbour)

    @property
    def internal_faces(self) -> slice:
        """Slice selecting the internal faces from any per-face array."""
        return slice(0, self.n_internal_faces)

    @property
    def boundary_faces(self) -> slice:
        """Slice selecting all boundary faces from any per-face array."""
        return slice(self.n_internal_faces, self.n_faces)

    @property
    def patch_names(self) -> tuple[str, ...]:
        return tuple(patch.name for patch in self.patches)

    def patch(self, name: str) -> Patch:
        """Returns the patch with the given name.

        Raises:
            KeyError: If there is no such patch.
        """
        for patch in self.patches:
            if patch.name == name:
                return patch
        raise KeyError(
            f"No patch names '{name}'. Available: {self.patch_names}."
        )

    # Geometry ----------------------------------------------------------------

    @functools.cached_property
    def face_centres(self) -> FloatArray:
        """Face centres ``Cf``, shape ``(n_faces, dim)``."""
        return _frozen(self.points[self.faces].mean(axis=1))

    @functools.cached_property
    def _cell_geometry(self) -> tuple[FloatArray, FloatArray]:
        """Cell centres and volumes via decomposition into sub elements.

        Each face is joined with an estimated cell centre into a sub=element:
        a segment in 1D, or a triangle in 2D. Volumes and centroids of the
        sub-elements are then summed, which is exact for convex cells. This is
        the analogue of the pyramid decomposition used by OpenFOAM.
        """
        # Every (cell, face) pair
        cells = np.concatenate([self.owner, self.neighbour])
        faces = np.concatenate(
            [np.arange(self.n_faces), np.arange(self.n_internal_faces)]
        )

        n_faces_per_cell = np.bincount(cells, minlength=self.n_cells)
        estimate = np.zeros((self.n_cells, self.dim))
        np.add.at(estimate, cells, self.face_centres[faces])
        estimate /= n_faces_per_cell[:, np.newaxis]

        apex = estimate[cells]
        if self.dim == 1:
            tip = self.face_centres[faces]
            sub_volume = np.abs(tip - apex)[:, 0]
            sub_centre = 0.5 * (tip + apex)
        else:
            p0 = self.points[self.faces[faces, 0]]
            p1 = self.points[self.faces[faces, 1]]
            a, b = p0 - apex, p1 - apex
            sub_volume = 0.5 * np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0])
            sub_centre = (apex + p0 + p1) / 3.0

        volumes = np.zeros(self.n_cells)
        np.add.at(volumes, cells, sub_volume)

        centres = np.zeros((self.n_cells, self.dim))
        np.add.at(centres, cells, sub_volume[:, np.newaxis] * sub_centre)

        with np.errstate(divide="ignore", invalid="ignore"):
            centres /= volumes[:, np.newaxis]
        return _frozen(centres), _frozen(volumes)

    @property
    def cell_centres(self) -> FloatArray:
        """Cell centres ``C``, shape ``(n_cells, dim)``."""
        return self._cell_geometry[0]

    @property
    def cell_volumes(self) -> FloatArray:
        """Cell volumes ``V``, shape ``(n_faces, dim)``."""
        return self._cell_geometry[1]

    @functools.cached_property
    def face_areas(self) -> FloatArray:
        """Face area vectors ``Sf``, shape ``(n_faces, dim)``.

        Area vectors point from the owner into the neighbour on internal faces
        and out of the domain on boundary faces. The orientation is derived
        from the geometry, so the order of points within a face does not
        matter.
        """
        if self.dim == 1:
            normals = np.ones((self.n_faces, 1))
        else:
            edge = self.points[self.faces[:, 1]] - self.points[self.faces[:, 0]]
            normals = np.column_stack([edge[:, 1], -edge[:, 0]])

        outward = self.face_centres - self.cell_centres[self.owner]
        sign = np.where(np.sum(normals * outward, axis=1) < 0.0, -1.0, 1.0)
        return _frozen(normals * sign[:, np.newaxis])

    @functools.cached_property
    def face_area_magnitudes(self) -> FloatArray:
        """Face area magnitudes ``|Sf|``, shape ``(n_faces,)``."""
        return _frozen(np.linalg.norm(self.face_areas, axis=1))

    @functools.cached_property
    def deltas(self) -> FloatArray:
        """Owner to neighbour vactors ``d``m shape ``(n_faces, dim)``.

        ``C[neighbours] - C[owner]`` on internal faces and
        ``Cf - C[owner]`` on boundary faces.
        """
        owner_centres = self.cell_centres[self.owner]
        other = self.face_centres.copy()
        other[self.internal_faces] = self.cell_centres[self.neighbour]
        return _frozen(other - owner_centres)
