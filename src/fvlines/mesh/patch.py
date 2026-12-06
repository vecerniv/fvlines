"""Boundary patches: named, contiguous blocks of boundary faces."""

import dataclasses


@dataclasses.dataclass(frozen=True)
class Patch:
    """A named, contiguous block of boundary faces.

    Attributes:
        name: Patch name, used to link boundary conditions.
        start: Index of the first patch face in the global face array.
        size: Number of faces in the patch.
    """

    name: str
    start: int
    size: int

    def __post_init__(self) -> None:
        if self.start < 0 or self.size < 0:
            raise ValueError(
                f"Patch '{self.name}': start and size must be non-negative,"
                f" got start={self.start} and size={self.size}."
            )

    @property
    def stop(self) -> int:
        """One past the index of the last patch face."""
        return self.start + self.size

    @property
    def faces(self) -> slice:
        """Slice selecting the patch faces from any per-face array."""
        return slice(self.start, self.stop)
