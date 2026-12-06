"""Method of lines solver for transient diffusion.

The finite volume method discretises space only. The result is a system of
ODEs, one per cell::

    dX_P/dt = (1 / V_P) * sum_f D_f |S_f| snGrad(X)_f

which is integrated in time with :func:`scipy.integrate.solve_ivp`.

The diffusivity may depend on the solution, ``D = D(X)``. In every evaluation
of the right-hand side:

1. ``D`` is evaluated in the cells.
2. On boundary faces, ``D_b = D(X_P)`` of the owner cell is used both by the
   boundary conditions and in the face flux, so that a ``Convective`` condition
   balances its transfer flux exactly.
3. ``D`` on internal faces is interpolated linearly.

The cumulative amount leaving through every patch is integrated alongside the
cell values, which makes an overall balance available as a check.
"""

from collections.abc import Callable, Iterable, Mapping
import dataclasses
import functools
import types
from typing import Any, Literal

import numpy as np
from numpy.typing import ArrayLike
from scipy import integrate
from scipy import sparse

from mpchi_p16 import fvc
from mpchi_p16._types import FloatArray
from mpchi_p16.fields import BoundaryField
from mpchi_p16.mesh.mesh import Mesh

type Diffusivity = Callable[[FloatArray], FloatArray]
"""Diffusivity as a function of the cell values, returning one value per
cell."""


@dataclasses.dataclass(frozen=True, eq=False)
class Diffusion:
    """Transient diffusion ``dX/dt = div(D(X) grad(X))``, discretised in space.

    Attributes:
        boundary: Boundary conditions on every patch of the mesh.
        diffusivity: A constant, or a function returning the diffusivity in
            every cell for given cell values.
    """

    boundary: BoundaryField
    diffusivity: float | Diffusivity

    @property
    def mesh(self) -> Mesh:
        """The mesh."""
        return self.boundary.mesh

    def cell_diffusivity(self, x: FloatArray) -> FloatArray:
        """Returns the diffusivity in every cell."""
        if callable(self.diffusivity):
            values = self.diffusivity(x)
        else:
            values = np.asarray(self.diffusivity)
        return np.broadcast_to(
            np.asarray(values, dtype=np.float64), (self.mesh.n_cells,)
        )

    def face_fluxes(self, x: FloatArray) -> FloatArray:
        """Returns ``D_f |S_f| snGrad(X)`` on all faces.

        On boundary faces, ``-flux`` is the rate leaving the domain.
        """
        d_cells = self.cell_diffusivity(x)
        d_boundary = d_cells[self.boundary.owner]
        x_boundary = self.boundary.evaluate(x, d_boundary)
        gamma = fvc.interpolate_linear(self.mesh, d_cells, d_boundary)
        return fvc.diffusive_flux(self.mesh, gamma, x, x_boundary)

    def rate(self, x: FloatArray) -> FloatArray:
        """Returns ``dX/dt`` in every cell."""
        fluxes = self.face_fluxes(x)
        return fvc.surface_sum(self.mesh, fluxes) / self.mesh.cell_volumes

    def patch_outflow(self, x: FloatArray) -> dict[str, float]:
        """Returns the flow rate leaving the domain through every patch."""
        outflow = -self.face_fluxes(x)[self.mesh.boundary_faces]
        return {
            name: float(outflow[self.boundary.local_faces(name)].sum())
            for name in self.mesh.patch_names
        }

    @functools.cached_property
    def jacobian_sparsity(self) -> sparse.csr_array:
        """Non-zero pattern of ``d(dX/dt)/dX``, each cell and its neighbours."""
        mesh = self.mesh
        internal_owner = mesh.owner[mesh.internal_faces]
        cells = np.arange(mesh.n_cells)
        rows = np.concatenate([cells, internal_owner, mesh.neighbour])
        cols = np.concatenate([cells, mesh.neighbour, internal_owner])
        pattern = sparse.coo_array(
            (np.ones(rows.size, dtype=bool), (rows, cols)),
            shape=(mesh.n_cells, mesh.n_cells),
        )
        return pattern.tocsr()


@dataclasses.dataclass(frozen=True)
class MeanValueEvent:
    """Detects when the volume-averaged value crosses a target.

    Pass instances to :func:`solve` through ``events``. With
    ``terminal=True`` the integration stops at the first crossing.

    Attributes:
        mesh: The mesh, for the cell volumes.
        target: The mean value to detect.
        terminal: Whether to stop the integration at the crossing.
        direction: ``-1`` for decreasing crossings only, ``1`` for
            increasing, ``0`` for both.
    """

    mesh: Mesh
    target: float
    terminal: bool = True
    direction: float = 0.0

    def __call__(self, t: float, x: FloatArray) -> float:
        volumes = self.mesh.cell_volumes
        return float(x @ volumes / volumes.sum()) - self.target


type Event = Callable[[float, FloatArray], float]
"""Event function of time and cell values, as in ``solve_ivp``."""


@dataclasses.dataclass(frozen=True, eq=False)
class Solution:
    """Results of :func:`solve`.

    Attributes:
        problem: The solved problem.
        t: Output times, shape ``(n_times,)``.
        x: Cell values at the output times, shape ``(n_times, n_cells)``.
        outflow: Cumulative amount that has left through every patch since
            the start, each of shape ``(n_times,)``.
        event_times: Times of the detected events, one array per event.
    """

    problem: Diffusion
    t: FloatArray
    x: FloatArray
    outflow: Mapping[str, FloatArray]
    event_times: tuple[FloatArray, ...]

    def total(self) -> FloatArray:
        """Volume integral of the field at every output time."""
        return np.asarray(
            self.x @ self.problem.mesh.cell_volumes, dtype=np.float64
        )

    def mean(self) -> FloatArray:
        """Volume averaged value at every output time."""
        return self.total() / self.problem.mesh.cell_volumes.sum()

    def total_outflow(self) -> FloatArray:
        """Cumulative amount that has left through all patches."""
        return np.sum(list(self.outflow.values()), axis=0)

    def balance_error(self) -> float:
        """Largest relative error of the overall balance.

        ``(total(0) - total(t)) - outflow(t)`` relative to ``|total(0)|``,
        it should be of the order of the solver tolerances.
        """
        total = self.total()
        lost = total[0] - total
        error = np.abs(lost - self.total_outflow()).max()
        return float(error / abs(total[0]))


type IvpMethod = Literal["RK45", "RK23", "DOP853", "Radau", "BDF", "LSODA"]
"""Methods literals accepted by ``solve_ivp`` to avoid the fuckass typing
errors."""


def solve(
    problem: Diffusion,
    initial: float | ArrayLike,
    t_span: tuple[float, float],
    t_eval: ArrayLike | None = None,
    events: Iterable[Event] = (),
    method: IvpMethod = "BDF",
    rtol: float = 1e-6,
    atol: float = 1e-9,
    **options: Any,
) -> Solution:
    """Integrates the semi-discrete system with ``solve_ivp``.

    Args:
        problem: The spatially discretized problem.
        initial: Initial cell values, a constant or one value per cell.
        t_span: Start and end time.
        t_eval: Output times, ``solve_ivp`` chooses if ``None``.
        events: Event functions of ``(t, x)``.
        method: An implicit ``solve_ivp`` method, the system is stiff.
        rtol: Relative tolerance.
        atol: Absolute tolerance, in units of the field.
        **options: Further keyword arguments for ``solve_ivp``.

    Returns:
        The solution at the output times.

    Raises:
        RuntimeError: If the integration fails.
    """
    mesh = problem.mesh
    n_cells = mesh.n_cells
    names = mesh.patch_names
    x0 = np.broadcast_to(
        np.asarray(initial, dtype=np.float64), (n_cells,)
    ).copy()

    # pylint: disable-next=invalid-name
    def rhs(_t: float, y: FloatArray) -> FloatArray:
        x = y[:n_cells]
        fluxes = problem.face_fluxes(x)
        rate = fvc.surface_sum(mesh, fluxes) / mesh.cell_volumes
        outflow = -fluxes[mesh.boundary_faces]
        per_patch = [
            outflow[problem.boundary.local_faces(name)].sum() for name in names
        ]
        return np.concatenate([rate, per_patch])

    wrapped = [_wrap_event(event, n_cells) for event in events]
    # Another fuckass typing workaround, scipy-stubs is dogshit
    eval_times = (
        None if t_eval is None else np.asarray(t_eval, dtype=np.float64).ravel()
    )

    result = integrate.solve_ivp(
        rhs,
        t_span,
        np.concatenate([x0, np.zeros(len(names))]),
        method=method,
        t_eval=eval_times,
        events=wrapped or None,
        rtol=rtol,
        atol=atol,
        jac_sparsity=_augmented_sparsity(problem),
        **options,
    )
    if not result.success:
        raise RuntimeError(f"Integration fails: {result.message}")

    outflow = {name: result.y[n_cells + i] for i, name in enumerate(names)}
    return Solution(
        problem=problem,
        t=result.t,
        x=result.y[:n_cells].T,
        outflow=types.MappingProxyType(outflow),
        event_times=tuple(result.t_events or ()),
    )


@dataclasses.dataclass(frozen=True)
class _CellEvent:
    """Adapts an event of ``(t, X)`` to the augmented state vector.

    ``solve_ivp`` reads ``terminal`` and ``direction`` as attributes.
    """

    event: Event
    n_cells: int
    terminal: bool
    direction: float

    def __call__(self, t: float, y: FloatArray) -> float:
        return self.event(t, y[: self.n_cells])


def _wrap_event(event: Event, n_cells: int) -> _CellEvent:
    """Wraps and event, keeping its ``terminal`` and ``direction``."""
    return _CellEvent(
        event,
        n_cells,
        terminal=bool(getattr(event, "terminal", False)),
        direction=float(getattr(event, "direction", 0.0)),
    )


def _augmented_sparsity(problem: Diffusion) -> sparse.csr_array:
    """Jacobian pattern including the cumulative patch outflows.

    The outflow through a patch depends on the owner cells of its faces, the
    outflows themselves do not feed back into the cell equations.
    """
    mesh = problem.mesh
    rows, cols = [], []
    for i, name in enumerate(mesh.patch_names):
        owners = problem.boundary.owner[problem.boundary.local_faces(name)]
        rows.append(np.full(owners.size, mesh.n_cells + i))
        cols.append(owners)
    n_total = mesh.n_cells + len(mesh.patch_names)
    outflow_rows = sparse.coo_array(
        (
            np.ones(sum(r.size for r in rows), dtype=bool),
            (np.concatenate(rows), np.concatenate(cols)),
        ),
        shape=(n_total, n_total),
    )
    cells = sparse.block_diag(
        [
            problem.jacobian_sparsity,
            sparse.csr_array((len(mesh.patch_names), len(mesh.patch_names))),
        ],
        format="csr",
    )
    return sparse.csr_array(cells + outflow_rows)
