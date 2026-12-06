"""The flow's domain: the area the flow simulates, its shape set once by the app. How and why: modules/flow/FLOW.md,
"The domain and L"."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Domain:
    """The area the flow simulates, `aspect` its width over its height. Its sides are in L, the characteristic
    length, its shorter side; every stage is a grid on it."""
    aspect: float

    @property
    def size(self) -> tuple[float, float]:
        """Its width and height in L: the shorter one 1."""
        shorter: float = min(self.aspect, 1.0)
        return (self.aspect / shorter, 1.0 / shorter)

    @property
    def rdx(self) -> tuple[float, float]:
        """The uv one L crosses on x and on y."""
        width, height = self.size
        return (1.0 / width, 1.0 / height)
