"""A tiny OpenFOAM-style finite volume library for transient diffusion.

The modules mirror the structure of OpenFOAM:

* :mod:`~fvlines.mesh`: owner/neighbour mesh. generators and checks.
* :mod:`~fvlines.boundary`: boundary conditions.
* :mod:`~fvlines.fields`: boundary values of a cell-centred field.
* :mod:`~fvlines.fvc`: explicit finite volume calculus.
* :mod:`~fvlines.solver`: method-of-lines time integration with SciPy.
"""

from importlib import metadata

from fvlines import fvc
from fvlines import mesh
from fvlines.boundary import Convective
from fvlines.boundary import FixedGradient
from fvlines.boundary import FixedValue
from fvlines.boundary import Mixed
from fvlines.boundary import PatchField
from fvlines.boundary import ZeroGradient
from fvlines.fields import BoundaryField
from fvlines.solver import Diffusion
from fvlines.solver import MeanValueEvent
from fvlines.solver import Solution
from fvlines.solver import solve

__version__ = metadata.version("fvlines")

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
