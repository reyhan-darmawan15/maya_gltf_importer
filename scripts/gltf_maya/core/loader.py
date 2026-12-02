"""glTF 2.0 (.gltf / .glb) document loader and buffer resolver."""

from __future__ import annotations

import base64
import json
import os
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import unquote

from .glb import is_glb_bytes, parse_glb
from .types import GLTFDocument

SUPPORTED_EXTENSIONS = frozenset(
    {
        "KHR_lights_punctual",
        "KHR_materials_clearcoat",
        "KHR_materials_emissive_strength",
        "KHR_materials_ior",
        "KHR_materials_pbrSpecularGlossiness",
        "KHR_materials_specular",
        "KHR_materials_transmission",
        "KHR_materials_unlit",
        "KHR_texture_transform",
    }
)


class GLTFLoadError(ValueError):
    """Raised when a glTF 2.0 file cannot be loaded or violates required constraints."""


def decode_data_uri(uri: str) -> Tuple[bytes, Optional[str]]:
    """Decode an RFC 2397 data URI and return (raw_bytes, mime_type_or_none)."""
    if not uri.startswith("data:"):
        raise GLTFLoadError("Not a valid data URI.")
    header, _, payload = uri[5:].partition(",")
    if not _:
        raise GLTFLoadError("Malformed data URI: missing comma separator.")

    parts = [p for p in header.split(";") if p]
    is_base64 = False
    mime_type: Optional[str] = None
    for part in parts:
        if part.lower() == "base64":
            is_base64 = True
        elif "/" in part and mime_type is None:
            mime_type = part.lower()

    if is_base64:
        return base64.b64decode(payload), mime_type
    return unquote(payload).encode("utf-8"), mime_type


def load_gltf(file_path: str) -> GLTFDocument:
    """Load a .gltf or .glb file and resolve all referenced binary buffers."""
    abs_path = os.path.abspath(file_path)
    if not os.path.isfile(abs_path):
        raise FileNotFoundError(f"glTF file not found: {abs_path}")

    base_dir = os.path.dirname(abs_path)
    with open(abs_path, "rb") as f:
        raw_bytes = f.read()

    bin_chunk: Optional[bytes] = None
    if is_glb_bytes(raw_bytes) or abs_path.lower().endswith(".glb"):
        raw_json, bin_chunk = parse_glb(raw_bytes)
    else:
        try:
            raw_json = json.loads(raw_bytes.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise GLTFLoadError(f"Invalid glTF JSON in '{abs_path}': {exc}") from exc

    if not isinstance(raw_json, dict):
        raise GLTFLoadError("Top-level glTF JSON value must be an object.")

    asset = raw_json.get("asset")
    if not isinstance(asset, dict) or "version" not in asset:
        raise GLTFLoadError("Missing required 'asset.version' property per glTF 2.0 spec.")

    version_str = str(asset.get("version", ""))
    if not version_str.startswith("2."):
        raise GLTFLoadError(f"Unsupported glTF version '{version_str}'; expected 2.x.")

    min_version = asset.get("minVersion")
    if min_version is not None:
        try:
            major, minor = (int(x) for x in str(min_version).split(".")[:2])
            if (major, minor) > (2, 0):
                raise GLTFLoadError(
                    f"glTF file requires minVersion {min_version}, which exceeds supported 2.0."
                )
        except ValueError:
            pass

    warnings: List[str] = []
    extensions_used = list(raw_json.get("extensionsUsed", []))
    extensions_required = list(raw_json.get("extensionsRequired", []))

    for ext in extensions_required:
        if ext == "KHR_draco_mesh_compression":
            raise GLTFLoadError(
                "This file requires 'KHR_draco_mesh_compression', which is not supported "
                "without an external Draco decoder."
            )
        if ext not in SUPPORTED_EXTENSIONS:
            warnings.append(
                f"Required glTF extension '{ext}' is not explicitly supported; "
                "results may be incomplete."
            )

    buffers = _resolve_buffers(raw_json.get("buffers", []), base_dir, bin_chunk)

    return GLTFDocument(
        raw=raw_json,
        source_path=abs_path,
        base_dir=base_dir,
        buffers=buffers,
        extensions_used=extensions_used,
        extensions_required=extensions_required,
        warnings=warnings,
    )


def _resolve_buffers(
    buffer_defs: List[Dict[str, Any]],
    base_dir: str,
    bin_chunk: Optional[bytes],
) -> List[bytes]:
    resolved: List[bytes] = []
    for idx, buf_def in enumerate(buffer_defs):
        uri = buf_def.get("uri")
        byte_length = int(buf_def.get("byteLength", 0))

        if uri is None:
            if idx == 0 and bin_chunk is not None:
                data = bin_chunk
            else:
                raise GLTFLoadError(
                    f"Buffer {idx} has no 'uri' and no matching GLB BIN chunk."
                )
        elif uri.startswith("data:"):
            data, _ = decode_data_uri(uri)
        elif "://" in uri and not uri.lower().startswith("file://"):
            raise GLTFLoadError(f"Unsupported remote buffer URI scheme: '{uri}'.")
        else:
            rel_path = uri[7:] if uri.lower().startswith("file://") else uri
            rel_path = unquote(rel_path)
            buf_path = os.path.normpath(os.path.join(base_dir, rel_path))
            if not os.path.isfile(buf_path):
                raise FileNotFoundError(f"Referenced glTF buffer file not found: {buf_path}")
            with open(buf_path, "rb") as bf:
                data = bf.read()

        if byte_length > len(data):
            raise GLTFLoadError(
                f"Buffer {idx} length ({len(data)} bytes) is smaller than declared "
                f"byteLength ({byte_length} bytes)."
            )
        resolved.append(data)

    return resolved
