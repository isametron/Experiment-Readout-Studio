"""Dataset loaders. Each converts a raw dataset into ExperimentData.

LOADERS is the registry the app and scripts use, so they never import a
specific dataset module.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from readout.loaders import hillstrom
from readout.schema import ExperimentData


@dataclass(frozen=True)
class Loader:
    load: Callable[[], ExperimentData]
    path: Path  # raw file the loader reads

    @property
    def available(self) -> bool:
        return self.path.exists()


LOADERS: dict[str, Loader] = {
    "hillstrom": Loader(hillstrom.load_hillstrom, hillstrom.DEFAULT_PATH),
}


def available_datasets() -> list[str]:
    """Names of datasets whose raw files have been downloaded."""
    return [name for name, loader in LOADERS.items() if loader.available]
