# fvlines

A tiny OpenFOAM-style finite volume library for transient diffusion,
solved by the method of lines.

Written as a student project for the course *Mathematical Modelling of
Processes in Chemical Engineering* at UCT Prague, to model moisture
diffusion in a drying apple slice.

## What it does

The finite volume method discretises space on a cell-centred mesh. The
resulting ODE system is integrated in time with `scipy.integrate.solve_ivp`.
The diffusivity may depend on the solution, `D = D(X)`.

The structure follows OpenFOAM:

| fvlines | OpenFOAM |
|---|---|
| `mesh.Mesh` (`points`, `faces`, `owner`, `neighbour`, patches) | `polyMesh` / `fvMesh` |
| `mesh.line`, `mesh.graded_points` | `blockMesh`, `simpleGrading` |
| `mesh.check_mesh` | `checkMesh` |
| `FixedValue`, `ZeroGradient`, `FixedGradient`, `Mixed` | the boundary conditions of the same names |
| `Convective` | a derived `mixed` condition |
| `fvc.interpolate_linear`, `fvc.sn_grad`, `fvc.laplacian` | `linear`, `fvc::snGrad`, `fvc::laplacian` |

Only a 1D mesh generator is included for now. The `Mesh` class itself
also handles 2D meshes.

## Installation

```bash
pip install fvlines
```

Requires Python 3.12+, NumPy and SciPy.

## Example

Drying of a 1 cm slab from both faces, modelled on half the thickness with
symmetry at the centre:

```python
import numpy as np
import fvlines as fv

mesh = fv.mesh.line(5e-3, 50, grading=0.2, patch_names=("centre", "surface"))

boundary = fv.BoundaryField(
    mesh, {"centre": fv.ZeroGradient(), "surface": fv.Convective(2e-7, 0.2)}
)
problem = fv.Diffusion(boundary, diffusivity=lambda x: 1e-9 * np.exp(0.3 * (x - 4.0)))

dried = fv.MeanValueEvent(mesh, target=0.2 + 0.1 * (4.0 - 0.2), direction=-1)
solution = fv.solve(problem, initial=4.0, t_span=(0.0, 1e7), events=[dried])

solution.mean()           # drying curve
solution.event_times[0]   # time to reach the target mean
solution.balance_error()  # overall mass balance check
```

## License

GPL-3.0-or-later. See [LICENSE](LICENSE).

OpenFOAM is a registered trademark of OpenCFD Ltd. This project is not
affiliated with or endorsed by OpenCFD Ltd.
