"""Resource admission control for local generation."""

from dataclasses import dataclass

import psutil

from leangraph_ai.exceptions import (
    ConfigurationError,
    ResourceLimitError,
)


@dataclass(frozen=True, slots=True)
class ResourceSnapshot:
    total_ram_gb: float
    available_ram_gb: float
    used_ram_gb: float
    ram_usage_percent: float
    process_rss_mib: float


class ResourceGuard:
    """Check system resources before model generation."""

    def __init__(
        self,
        min_available_ram_gb: float = 3.0,
        max_ram_usage_percent: float = 80.0,
    ) -> None:

        if not min_available_ram_gb > 0:
            raise ConfigurationError(
                "Minimum available RAM must be positive."
            )

        if not 0 < max_ram_usage_percent <= 100:
            raise ConfigurationError(
                "Invalid RAM usage threshold."
            )

        self.min_available_ram_gb = (
            min_available_ram_gb
        )

        self.max_ram_usage_percent = (
            max_ram_usage_percent
        )

    def snapshot(self) -> ResourceSnapshot:

        memory = psutil.virtual_memory()

        process = psutil.Process()

        return ResourceSnapshot(
            total_ram_gb=memory.total / 1024**3,

            available_ram_gb=(
                memory.available / 1024**3
            ),

            used_ram_gb=memory.used / 1024**3,

            ram_usage_percent=memory.percent,

            process_rss_mib=(
                process.memory_info().rss / 1024**2
            ),
        )

    def check(self) -> ResourceSnapshot:

        snapshot = self.snapshot()

        if (
            snapshot.available_ram_gb
            < self.min_available_ram_gb
        ):
            raise ResourceLimitError(
                "Insufficient available RAM for generation: "
                f"{snapshot.available_ram_gb:.2f} GiB available."
            )

        if (
            snapshot.ram_usage_percent
            >= self.max_ram_usage_percent
        ):
            raise ResourceLimitError(
                "System RAM usage exceeds the configured "
                "generation threshold."
            )

        return snapshot