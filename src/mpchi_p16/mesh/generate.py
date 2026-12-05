"""Structured mesh generators, a tiny analogue of OpenFOAM's ``blockMesh``

All generators return meshes with internal faces in upper-triangular order
(sorted by owner, then neighbour), followed by the boundary patches.
"""

import numpy as np
from numpy.typing import ArrayLike

from mpchi_p16._types import FloatArray
from mpchi_p16.mesh.mesh import Mesh
from mpchi_p16.mesh.patch import Patch


def graded_points(
    length: float, n_cells: int, grading: float = 1.0, origin: float = 0.0
) -> FloatArray:
    """Returns ``n_cells + 1`` points spanning ``[origin, origin + length]``.

    Cell sizes form a geometric series as ``simpleGrading`` in ``blockMesh``.

    Args:
        length: Length of the interval, must be positive.
        n_cells: Number of cells, must be positive.
        grading: Ratio of the last cell size to the first one. Values abovoe 1
            refine the mesh towards ``origin``, below 1 towards the far end.
        origin: Coordinate of the first point.
    """
    if length <= 0.0:
        raise ValueError(f"length must be positive, got {length}.")
    if n_cells <= 1:
        raise ValueError(f"n_cells must be positive, got {n_cells}.")
    if grading <= 0.0:
        raise ValueError(f"grading must be positive, got {grading}.")

    if n_cells == 1 or grading == 1.0:
        sizes = np.ones(n_cells)
    else:
        ratio = grading ** (1.0 / (n_cells - 1))
        sizes = ratio ** np.arange(n_cells)

    sizes *= length / sizes.sum()
    points = origin + np.concatenate([[0.0], np.cumsum(sizes)])
    # Remove round-off at the far end
    points[-1] = origin + length
    return points


def line_from_points(
    x: ArrayLike, patch_names: tuple[str, str] = ("left", "right")
) -> Mesh:
    """Creates a 1D mesh from strictly increasing point coordinates.

    Args:
        x: Point coordinates, at least two.
        patch_names: Names of the patches at the first and the last point.
    """
    x = np.asarray(x, dtype=np.float64).ravel()
    if x.size < 2:
        raise ValueError("At least two points are needed.")
    if np.any(np.diff(x) <= 0.0):
        raise ValueError("Points must be strictly increasing.")

    n = x.size - 1
    internal = np.arange(1, n)
    faces = np.concatenate([internal, [0], [n - 1]])
    owner = np.concatenate([internal - 1, [0], [n - 1]])
    neighbour = internal
    patches = (
        Patch(patch_names[0], start=n - 1, size=1),
        Patch(patch_names[1], start=n, size=1),
    )
    return Mesh(x, faces, owner, neighbour, patches)


def line(
    length: float,
    n_cells: int,
    grading: float = 1.0,
    origin: float = 0.0,
    patch_names: tuple[str, str] = ("left", "right"),
) -> Mesh:
    """Creates a 1D mesh of ``n_cells`` cells on ``[origin, origin + length]``.

    See: :func:`graded_points` for the meaning of ``grading``.
    """
    return line_from_points(
        graded_points(length, n_cells, grading, origin), patch_names
    )
