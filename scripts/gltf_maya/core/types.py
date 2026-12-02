"""Typed data models for parsed glTF 2.0 assets."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class GLTFDocument:
    """In-memory representation of a glTF 2.0 JSON document and resolved buffers."""

    raw: Dict[str, Any]
    source_path: str
    base_dir: str
    buffers: List[bytes] = field(default_factory=list)
    extensions_used: List[str] = field(default_factory=list)
    extensions_required: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)

    @property
    def asset(self) -> Dict[str, Any]:
        return self.raw.get("asset", {})

    @property
    def scenes(self) -> List[Dict[str, Any]]:
        return self.raw.get("scenes", [])

    @property
    def default_scene(self) -> Optional[int]:
        return self.raw.get("scene")

    @property
    def nodes(self) -> List[Dict[str, Any]]:
        return self.raw.get("nodes", [])

    @property
    def meshes(self) -> List[Dict[str, Any]]:
        return self.raw.get("meshes", [])

    @property
    def skins(self) -> List[Dict[str, Any]]:
        return self.raw.get("skins", [])

    @property
    def materials(self) -> List[Dict[str, Any]]:
        return self.raw.get("materials", [])

    @property
    def textures(self) -> List[Dict[str, Any]]:
        return self.raw.get("textures", [])

    @property
    def images(self) -> List[Dict[str, Any]]:
        return self.raw.get("images", [])

    @property
    def samplers(self) -> List[Dict[str, Any]]:
        return self.raw.get("samplers", [])

    @property
    def accessors(self) -> List[Dict[str, Any]]:
        return self.raw.get("accessors", [])

    @property
    def buffer_views(self) -> List[Dict[str, Any]]:
        return self.raw.get("bufferViews", [])

    @property
    def animations(self) -> List[Dict[str, Any]]:
        return self.raw.get("animations", [])

    @property
    def cameras(self) -> List[Dict[str, Any]]:
        return self.raw.get("cameras", [])

    @property
    def extensions(self) -> Dict[str, Any]:
        return self.raw.get("extensions", {})
