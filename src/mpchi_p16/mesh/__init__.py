"""Finite volume mesh. Storage, generation and quality checks."""

from mpchi_p16.mesh.check import check_mesh
from mpchi_p16.mesh.check import MeshCheck
from mpchi_p16.mesh.check import MeshError
from mpchi_p16.mesh.generate import graded_points
from mpchi_p16.mesh.generate import line
from mpchi_p16.mesh.generate import line_from_points
from mpchi_p16.mesh.mesh import Mesh
from mpchi_p16.mesh.patch import Patch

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
