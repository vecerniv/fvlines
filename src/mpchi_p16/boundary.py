"""Boundary conditions for the boundary patches.

Every condition computes the field value on its patch face ``X_b`` from the
values in the owner cells ``X_P`` and the owner to face distances ``delta``.
Face fluxes are then computed from ``X_b`` exactly as on internal faces with
``(X_b - X_P) / delta``.

On an orthogonal mesh this is equivalent to a ghost cell mirrored across the
face holding the value ``X_g = 2 * X_b - X_P``.
"""

import abc
import dataclasses

import numpy as np

from mpchi_p16._types import FloatArray


class PatchField(abc.ABC):
    """A boundary condition on one patch."""

    @abc.abstractmethod
    def evaluate(
        self,
        x_owner: FloatArray,
        delta: FloatArray,
        diffusivity: FloatArray | None = None,
    ) -> FloatArray:
        """Returns the field values on the patch faces.

        Args:
            x_owner: Values in the owner cells of the patch faces.
            delta: Distances from the owner cell centres to the face centres.
            diffusivity: Diffusivity on the patch faces. Only conditions that
                prescribe a flux through a transfer coefficient require this.

        Returns:
            Face values with the same shape as ``x_owner``.
        """


@dataclasses.dataclass(frozen=True)
class FixedValue(PatchField):
    """Prescribed face value (Dirichlet).

    Attributes:
        value: The face value.
    """

    value: float

    def evaluate(
        self,
        x_owner: FloatArray,
        delta: FloatArray,
        diffusivity: FloatArray | None = None,
    ) -> FloatArray:
        return np.full_like(x_owner, self.value)


@dataclasses.dataclass(frozen=True)
class ZeroGradient(PatchField):
    """Zero normal gradient.

    Used for planes of symmetry and impermeable walls.
    """

    def evaluate(
        self,
        x_owner: FloatArray,
        delta: FloatArray,
        diffusivity: FloatArray | None = None,
    ) -> FloatArray:
        return np.array(x_owner, dtype=np.float64)


@dataclasses.dataclass(frozen=True)
class FixedGradient(PatchField):
    """Prescribed outward normal gradient (Neumann).

    Attributes:
        gradient: Outward normal gradient of the field.
    """

    gradient: float

    def evaluate(
        self,
        x_owner: FloatArray,
        delta: FloatArray,
        diffusivity: FloatArray | None = None,
    ) -> FloatArray:
        return np.asarray(x_owner + self.gradient * delta, dtype=np.float64)


def mixed_value(
    x_owner: FloatArray,
    delta: FloatArray,
    ref_value: float,
    ref_gradient: float,
    value_fraction: float | FloatArray,
) -> FloatArray:
    """Blends a fixed value and a fixed gradient.

    ``X_b = f * ref_value + (1 - f) * (X_P + ref_gradient * delta)``.
    """
    fixed_gradient = x_owner + ref_gradient * delta
    return np.asarray(
        value_fraction * ref_value + (1.0 - value_fraction) * fixed_gradient,
        dtype=np.float64,
    )


@dataclasses.dataclass(frozen=True)
class Mixed(PatchField):
    """Blend of a fixed value and a fixed gradient.

    Attributes:
        ref_value: Value approached as ``value_fraction`` goes to 1.
        ref_gradient: Outward gradient approached as ``value_fraction`` goes
            to 0.
        value_fraction: Blending coefficient between 0 and 1.
    """

    ref_value: float
    ref_gradient: float
    value_fraction: float

    def __post_init__(self) -> None:
        if not 0.0 <= self.value_fraction <= 1.0:
            raise ValueError(
                f"value_fraction must lie in [0, 1], got {self.value_fraction}."
            )

    def evaluate(
        self,
        x_owner: FloatArray,
        delta: FloatArray,
        diffusivity: FloatArray | None = None,
    ) -> FloatArray:
        return mixed_value(
            x_owner,
            delta,
            self.ref_value,
            self.ref_gradient,
            self.value_fraction,
        )


@dataclasses.dataclass(frozen=True)
class Convective(PatchField):
    """Convective exchange with an ambient, derived from ``Mixed``.

    The diffusive flux leaving through the face equals the transfer flux::

        -D * (X_b - X_P) / delta = transfer_coefficient * (X_b - ambient_value)

    which is ``Mixed`` with ``ref_value = ambient_value``,
    ``ref_gradient = 0`` and
    ``value_fraction = transfer_coefficient / (transfer_coefficient +
    D / delta)``, recomputed on every evaluation.

    Attributes:
        transfer_coefficient: Surface transfer coefficient.
        ambient_value: Field value in equilibrium with the ambient.
    """

    transfer_coefficient: float
    ambient_value: float

    def __post_init__(self) -> None:
        if self.transfer_coefficient < 0.0:
            raise ValueError(
                "transfer_coefficient must be non-negative, got"
                f" {self.transfer_coefficient}."
            )

    def value_fraction(
        self,
        delta: FloatArray,
        diffusivity: FloatArray,
    ) -> FloatArray:
        """Returns ``h / (h + D / delta)`` on every face."""
        conductance = diffusivity / delta
        return np.asarray(
            self.transfer_coefficient
            / (self.transfer_coefficient + conductance),
            dtype=np.float64,
        )

    def evaluate(
        self,
        x_owner: FloatArray,
        delta: FloatArray,
        diffusivity: FloatArray | None = None,
    ) -> FloatArray:
        if diffusivity is None:
            raise ValueError("Convective nees the diffusivity in its faces.")

        return mixed_value(
            x_owner,
            delta,
            self.ambient_value,
            0.0,
            self.value_fraction(delta, diffusivity),
        )
