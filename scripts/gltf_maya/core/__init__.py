"""Core glTF 2.0 container, JSON, and accessor parsing utilities."""

from .accessor import read_accessor
from .glb import CHUNK_TYPE_BIN, CHUNK_TYPE_JSON, GLB_MAGIC, GLBFormatError, is_glb_bytes, parse_glb
from .loader import GLTFLoadError, SUPPORTED_EXTENSIONS, decode_data_uri, load_gltf
from .types import GLTFDocument

__all__ = [
    "CHUNK_TYPE_BIN",
    "CHUNK_TYPE_JSON",
    "GLBFormatError",
    "GLB_MAGIC",
    "GLTFDocument",
    "GLTFLoadError",
    "SUPPORTED_EXTENSIONS",
    "decode_data_uri",
    "is_glb_bytes",
    "load_gltf",
    "parse_glb",
    "read_accessor",
]
