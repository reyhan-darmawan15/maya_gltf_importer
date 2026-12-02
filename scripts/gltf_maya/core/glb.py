"""GLB 2.0 binary container parser per Khronos glTF 2.0 Specification section 4.4."""

from __future__ import annotations

import json
import struct
from typing import Any, Dict, Optional, Tuple

GLB_MAGIC = 0x46546C67  # b"glTF"
GLB_VERSION = 2
CHUNK_TYPE_JSON = 0x4E4F534A  # b"JSON"
CHUNK_TYPE_BIN = 0x004E4942   # b"BIN\x00"

_HEADER_STRUCT = struct.Struct("<III")
_CHUNK_HEADER_STRUCT = struct.Struct("<II")


class GLBFormatError(ValueError):
    """Raised when a GLB container violates the glTF 2.0 binary specification."""


def is_glb_bytes(data: bytes) -> bool:
    """Return True if the byte buffer begins with the glTF binary magic header."""
    return len(data) >= 4 and data[:4] == b"glTF"


def parse_glb(data: bytes) -> Tuple[Dict[str, Any], Optional[bytes]]:
    """Parse a GLB 2.0 byte buffer and return (json_dict, bin_chunk_or_none)."""
    if len(data) < _HEADER_STRUCT.size:
        raise GLBFormatError("File is too small to be a valid GLB 2.0 container.")

    magic, version, total_length = _HEADER_STRUCT.unpack_from(data, 0)
    if magic != GLB_MAGIC:
        raise GLBFormatError(f"Invalid GLB magic header: 0x{magic:08X}.")
    if version != GLB_VERSION:
        raise GLBFormatError(f"Unsupported GLB version: {version} (expected 2).")
    if total_length > len(data):
        raise GLBFormatError(
            f"Truncated GLB file: header declares {total_length} bytes, got {len(data)}."
        )

    offset = _HEADER_STRUCT.size
    end = total_length
    json_data: Optional[Dict[str, Any]] = None
    bin_data: Optional[bytes] = None
    chunk_index = 0

    while offset < end:
        if offset + _CHUNK_HEADER_STRUCT.size > end:
            raise GLBFormatError(f"Truncated GLB chunk header at offset {offset}.")

        chunk_length, chunk_type = _CHUNK_HEADER_STRUCT.unpack_from(data, offset)
        offset += _CHUNK_HEADER_STRUCT.size

        if offset + chunk_length > end:
            raise GLBFormatError(
                f"GLB chunk {chunk_index} exceeds declared length "
                f"({offset + chunk_length} > {end})."
            )

        chunk_bytes = data[offset : offset + chunk_length]
        offset += chunk_length

        if chunk_index == 0:
            if chunk_type != CHUNK_TYPE_JSON:
                raise GLBFormatError(
                    f"First GLB chunk must be JSON (0x{CHUNK_TYPE_JSON:08X}), "
                    f"got 0x{chunk_type:08X}."
                )
            json_text = chunk_bytes.decode("utf-8")
            json_data = json.loads(json_text)
        elif chunk_type == CHUNK_TYPE_BIN and bin_data is None:
            bin_data = chunk_bytes
        # Unknown chunks are ignored per glTF 2.0 spec section 4.4.2.

        chunk_index += 1

    if json_data is None:
        raise GLBFormatError("GLB container is missing required JSON chunk.")

    return json_data, bin_data
