"""Delaunay circumsphere method rankings for the absolute performance summary."""

import math
from dataclasses import dataclass


@dataclass
class CircumspherePerformanceData:
    """Represents circumsphere containment performance data."""

    method: str  # insphere, insphere_distance, insphere_lifted
    time_ns: float
    relative_performance: float | None = None
    # Caller-supplied annotation only. Use get_winner() or lowest_mean_methods() for rankings.
    winner: bool = False


@dataclass
class CircumsphereTestCase:
    """Represents a circumsphere test case with multiple method results."""

    test_name: str
    dimension: str
    methods: dict[str, CircumspherePerformanceData]
    is_boundary_case: bool = False  # True for boundary/edge cases with early-exit optimizations

    def lowest_mean_methods(self) -> tuple[str, ...]:
        """List all minima by name using the unrounded observed means."""
        for method in self.methods.values():
            if isinstance(method.time_ns, bool) or not math.isfinite(method.time_ns) or method.time_ns <= 0:
                raise ValueError(f"expected a positive finite timing for {method.method!r}")
        minimum = min((method.time_ns for method in self.methods.values()), default=None)
        return tuple(sorted(name for name, method in self.methods.items() if method.time_ns == minimum))

    def get_winner(self) -> str | None:
        """Return the unique minimum, or None for a tie or an empty sample."""
        minima = self.lowest_mean_methods()
        return minima[0] if len(minima) == 1 else None
