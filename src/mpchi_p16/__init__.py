"""A tiny OpenFOAM-style finite volume library for transient diffusion.

The modules mirror the structure of OpenFOAM:

* :mod:`~mpchi_p16.mesh`: owner/neighbour mesh. generators and checks.
* :mod:`~mpchi_p16.boundary`: boundary conditions.
* :mod:`~mpchi_p16.fields`: boundary values of a cell-centred field.
* :mod:`~mpchi_p16.fvc`: explicit finite volume calculus.
* :mod:`~mpchi_p16.solver`: method-of-lines time integration with SciPy.
"""

from importlib import metadata

from mpchi_p16 import fvc
from mpchi_p16 import mesh
from mpchi_p16.boundary import Convective
from mpchi_p16.boundary import FixedGradient
from mpchi_p16.boundary import FixedValue
from mpchi_p16.boundary import Mixed
from mpchi_p16.boundary import PatchField
from mpchi_p16.boundary import ZeroGradient
from mpchi_p16.fields import BoundaryField
from mpchi_p16.solver import Diffusion
from mpchi_p16.solver import MeanValueEvent
from mpchi_p16.solver import Solution
from mpchi_p16.solver import solve

__version__ = metadata.version("mpchi_p16")

__all__ = [
    "BoundaryField",
    "Convective",
    "Diffusion",
    "FixedGradient",
    "FixedValue",
    "MeanValueEvent",
    "Mixed",
    "PatchField",
    "Solution",
    "ZeroGradient",
    "__version__",
    "fvc",
    "mesh",
    "solve",
]
