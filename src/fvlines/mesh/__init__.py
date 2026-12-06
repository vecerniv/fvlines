"""Finite volume mesh. Storage, generation and quality checks."""

from fvlines.mesh.check import check_mesh
from fvlines.mesh.check import MeshCheck
from fvlines.mesh.check import MeshError
from fvlines.mesh.generate import graded_points
from fvlines.mesh.generate import line
from fvlines.mesh.generate import line_from_points
from fvlines.mesh.mesh import Mesh
from fvlines.mesh.patch import Patch

__all__ = [
    "Mesh",
    "MeshCheck",
    "MeshError",
    "Patch",
    "check_mesh",
    "graded_points",
    "line",
    "line_from_points",
]
