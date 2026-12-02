"""Autodesk Maya glTF 2.0 (.gltf / .glb) Importer Package."""

from __future__ import annotations

from .importer import ImportSummary, import_gltf
from .options import ImportOptions

__version__ = "1.0.0"

__all__ = [
    "ImportOptions",
    "ImportSummary",
    "__version__",
    "import_gltf",
]
