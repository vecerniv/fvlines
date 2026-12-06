"""Boundary values of a cell-centered field on a mesh.

The ODE solver holds the state, :class:`BoundaryField` therefore hold no
values itself. It ties one boundary condition to every patch of a mesh and
evaluated them for any state.
"""

from collections.abc import Mapping
import dataclasses
import functools
import types

import numpy as np

from mpchi_p16._types import FloatArray
from mpchi_p16._types import IntArray
from mpchi_p16.boundary import PatchField
from mpchi_p16.mesh.mesh import Mesh


@dataclasses.dataclass(frozen=True, eq=False)
class BoundaryField:
    """Boundary conditions for every patch of a mesh.

    Boundary-face arrays have length ``mesh.n_boundary_faces`` and follow the
    mesh face order.

    Attributes:
        mesh: The mesh.
        conditions: One boundary condition per patch name.
    """

    mesh: Mesh
    conditions: Mapping[str, PatchField]

    def __post_init__(self) -> None:
        names = set(self.mesh.patch_names)
        given = set(self.conditions)

        missing = names - given
        if missing:
            raise ValueError(f"No boundary condition for patches {missing}.")

        unknown = given - names
        if unknown:
            raise ValueError(f"Unknown patches {unknown}, mesh has {names}.")

        object.__setattr__(
            self, "conditions", types.MappingProxyType(dict(self.conditions))
        )

    def local_faces(self, name: str) -> slice:
        """Slice of a patch within boundary-face arrays."""
        patch = self.mesh.patch(name)
        offset = self.mesh.n_internal_faces
        return slice(patch.start - offset, patch.stop - offset)

    @functools.cached_property
    def owner(self) -> IntArray:
        """Owner cells of all boundary faces."""
        return self.mesh.owner[self.mesh.boundary_faces]

    @functools.cached_property
    def delta(self) -> FloatArray:
        """Owner centre to face centre distances of all boundary faces."""
        deltas = self.mesh.deltas[self.mesh.boundary_faces]
        return np.asarray(np.linalg.norm(deltas, axis=1), dtype=np.float64)

    def evaluate(
        self,
        x: FloatArray,
        diffusivity: FloatArray | None = None,
    ) -> FloatArray:
        """Returns the field values on all boundary faces.

        Args:
            x: Cell values, shape ``(n_cells,)``.
            diffisivity: Diffusivity on the boundary faces, shape
                ``(n_boundary_faces,)``. Required by flux-type conditions.
        """
        x_owner = x[self.owner]
        values = np.empty(self.mesh.n_boundary_faces)
        for name, condition in self.conditions.items():
            faces = self.local_faces(name)
            values[faces] = condition.evaluate(
                x_owner[faces],
                self.delta[faces],
                None if diffusivity is None else diffusivity[faces],
            )
        return values

    def ghost_values(
        self,
        x: FloatArray,
        diffisivity: FloatArray | None = None,
    ) -> FloatArray:
        """Returns the equivalent ghost-cell values ``2 * X_b - X_P``.

        A ghost cell mirrored across a boundary face, combined with the
        central difference ``(X_g - X_P) / (2 * delta)``. Gives the same
        face gradient as ``(X_b - X_P) / delta``.
        """
        return 2.0 * self.evaluate(x, diffisivity) - x[self.owner]
