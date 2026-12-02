"""Programmatic glTF 2.0 and GLB 2.0 test fixtures for unit and Maya integration tests."""

from __future__ import annotations

import base64
import json
import math
import os
import struct
import zlib
from typing import Any, Dict, List, Tuple


def make_png_bytes(width: int = 2, height: int = 2, rgba: Tuple[int, int, int, int] = (255, 128, 64, 255)) -> bytes:
    """Create a valid minimal RGBA PNG byte payload in pure Python."""
    raw_rows = bytearray()
    pixel = bytes(rgba)
    for _ in range(height):
        raw_rows.append(0)  # filter type 0
        raw_rows.extend(pixel * width)

    def _chunk(tag: bytes, payload: bytes) -> bytes:
        crc = zlib.crc32(tag + payload) & 0xFFFFFFFF
        return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)
    idat = zlib.compress(bytes(raw_rows))
    return b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", idat) + _chunk(b"IEND", b"")


def pack_glb(gltf_dict: Dict[str, Any], bin_data: bytes, extra_chunk: bytes | None = None) -> bytes:
    """Pack a glTF JSON dict and BIN buffer into a valid GLB 2.0 byte container."""
    json_bytes = json.dumps(gltf_dict, separators=(",", ":")).encode("utf-8")
    json_pad = (4 - (len(json_bytes) % 4)) % 4
    json_bytes += b" " * json_pad

    bin_pad = (4 - (len(bin_data) % 4)) % 4
    bin_padded = bin_data + (b"\x00" * bin_pad)

    chunks = [
        struct.pack("<II", len(json_bytes), 0x4E4F534A) + json_bytes,
        struct.pack("<II", len(bin_padded), 0x004E4942) + bin_padded,
    ]
    if extra_chunk is not None:
        ex_pad = (4 - (len(extra_chunk) % 4)) % 4
        ex_padded = extra_chunk + (b"\x00" * ex_pad)
        chunks.append(struct.pack("<II", len(ex_padded), 0x54534554) + ex_padded)  # 'TEST'

    body = b"".join(chunks)
    total_len = 12 + len(body)
    header = struct.pack("<III", 0x46546C67, 2, total_len)
    return header + body


class BinBuilder:
    """Helper to append 4-byte-aligned binary blocks and record bufferViews."""

    def __init__(self) -> None:
        self.buf = bytearray()
        self.buffer_views: List[Dict[str, Any]] = []

    def add_view(self, data: bytes, target: int | None = None, byte_stride: int | None = None) -> int:
        pad = (4 - (len(self.buf) % 4)) % 4
        if pad:
            self.buf.extend(b"\x00" * pad)
        offset = len(self.buf)
        self.buf.extend(data)
        bv: Dict[str, Any] = {
            "buffer": 0,
            "byteOffset": offset,
            "byteLength": len(data),
        }
        if target is not None:
            bv["target"] = target
        if byte_stride is not None:
            bv["byteStride"] = byte_stride
        idx = len(self.buffer_views)
        self.buffer_views.append(bv)
        return idx


def create_rigged_morphed_gltf(out_dir: str, as_glb: bool = True) -> str:
    """Create a comprehensive rigged, morphed, textured, animated glTF/GLB asset."""
    os.makedirs(out_dir, exist_ok=True)
    bb = BinBuilder()

    # Triangle mesh (3 verts)
    positions = struct.pack("<9f", 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0)
    normals = struct.pack("<9f", 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0)
    uvs = struct.pack("<6f", 0.0, 0.25, 1.0, 0.25, 0.5, 0.75)
    # Vertex colors: UNSIGNED_BYTE normalized VEC4
    colors = struct.pack("<12B", 255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255)
    indices = struct.pack("<3H", 0, 1, 2)

    # Morph target 0: +1.0 Z delta on all verts
    morph_pos = struct.pack("<9f", 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0)

    # Skinning: 2 joints; vert 0 -> j0=1.0, vert 1 -> j0=0.5, j1=0.5, vert 2 -> j1=1.0
    joints_0 = struct.pack("<12B", 0, 0, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0)
    weights_0 = struct.pack(
        "<12H",
        65535, 0, 0, 0,
        32768, 32767, 0, 0,
        65535, 0, 0, 0,
    )

    # Inverse bind matrices (column-major): j0=identity, j1=translate(0, -1, 0)
    ibm0 = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]
    ibm1 = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, -1, 0, 1]
    ibms = struct.pack("<32f", *(ibm0 + ibm1))

    # Animation: 0.0s -> 1.0s
    anim_times = struct.pack("<2f", 0.0, 1.0)
    # LINEAR translation for j1: (0,1,0) -> (2,1,0)
    anim_trans = struct.pack("<6f", 0.0, 1.0, 0.0, 2.0, 1.0, 0.0)
    # CUBICSPLINE weight for target 0: [inTan0, val0, outTan0, inTan1, val1, outTan1]
    anim_weights = struct.pack("<6f", 0.0, 0.0, 0.0, 0.0, 0.8, 0.0)

    # Embedded PNG image
    png_bytes = make_png_bytes(2, 2, (200, 100, 50, 255))

    bv_pos = bb.add_view(positions, target=34962)
    bv_nrm = bb.add_view(normals, target=34962)
    bv_uv = bb.add_view(uvs, target=34962)
    bv_col = bb.add_view(colors, target=34962)
    bv_idx = bb.add_view(indices, target=34963)
    bv_morph = bb.add_view(morph_pos, target=34962)
    bv_j0 = bb.add_view(joints_0, target=34962)
    bv_w0 = bb.add_view(weights_0, target=34962)
    bv_ibm = bb.add_view(ibms)
    bv_atime = bb.add_view(anim_times)
    bv_atrans = bb.add_view(anim_trans)
    bv_aw = bb.add_view(anim_weights)
    bv_img = bb.add_view(png_bytes)

    accessors = [
        {"bufferView": bv_pos, "componentType": 5126, "count": 3, "type": "VEC3", "min": [0, 0, 0], "max": [1, 1, 0]},
        {"bufferView": bv_nrm, "componentType": 5126, "count": 3, "type": "VEC3"},
        {"bufferView": bv_uv, "componentType": 5126, "count": 3, "type": "VEC2"},
        {"bufferView": bv_col, "componentType": 5121, "count": 3, "type": "VEC4", "normalized": True},
        {"bufferView": bv_idx, "componentType": 5123, "count": 3, "type": "SCALAR"},
        {"bufferView": bv_morph, "componentType": 5126, "count": 3, "type": "VEC3"},
        {"bufferView": bv_j0, "componentType": 5121, "count": 3, "type": "VEC4"},
        {"bufferView": bv_w0, "componentType": 5123, "count": 3, "type": "VEC4", "normalized": True},
        {"bufferView": bv_ibm, "componentType": 5126, "count": 2, "type": "MAT4"},
        {"bufferView": bv_atime, "componentType": 5126, "count": 2, "type": "SCALAR", "min": [0.0], "max": [1.0]},
        {"bufferView": bv_atrans, "componentType": 5126, "count": 2, "type": "VEC3"},
        {"bufferView": bv_aw, "componentType": 5126, "count": 6, "type": "SCALAR"},
    ]

    images = [{"bufferView": bv_img, "mimeType": "image/png", "name": "albedoTex"}]
    if not as_glb:
        png_b64 = base64.b64encode(png_bytes).decode("ascii")
        images = [{"uri": f"data:image/png;base64,{png_b64}", "name": "albedoTex"}]

    gltf: Dict[str, Any] = {
        "asset": {"version": "2.0", "generator": "maya_gltf_importer_tests"},
        "extensionsUsed": ["KHR_lights_punctual"],
        "extensions": {
            "KHR_lights_punctual": {
                "lights": [
                    {
                        "name": "TestSpot",
                        "type": "spot",
                        "color": [1.0, 0.9, 0.8],
                        "intensity": 2.5,
                        "spot": {
                            "innerConeAngle": math.radians(15.0),
                            "outerConeAngle": math.radians(30.0),
                        },
                    }
                ]
            }
        },
        "scene": 0,
        "scenes": [{"name": "MainScene", "nodes": [0, 1, 3, 4]}],
        "nodes": [
            {"name": "MeshNode", "mesh": 0, "skin": 0},
            {"name": "JointRoot", "children": [2], "translation": [0.0, 0.0, 0.0]},
            {"name": "JointTip", "translation": [0.0, 1.0, 0.0]},
            {"name": "CamNode", "camera": 0, "translation": [0.0, 0.0, 5.0]},
            {
                "name": "LightNode",
                "translation": [0.0, 3.0, 2.0],
                "extensions": {"KHR_lights_punctual": {"light": 0}},
            },
        ],
        "cameras": [
            {
                "name": "TestPersp",
                "type": "perspective",
                "perspective": {
                    "yfov": math.radians(45.0),
                    "aspectRatio": 1.5,
                    "znear": 0.1,
                    "zfar": 500.0,
                },
            }
        ],
        "skins": [{"name": "RigSkin", "joints": [1, 2], "inverseBindMatrices": 8}],
        "meshes": [
            {
                "name": "TestTri",
                "weights": [0.25],
                "extras": {"targetNames": ["LiftZ"]},
                "primitives": [
                    {
                        "attributes": {
                            "POSITION": 0,
                            "NORMAL": 1,
                            "TEXCOORD_0": 2,
                            "COLOR_0": 3,
                            "JOINTS_0": 6,
                            "WEIGHTS_0": 7,
                        },
                        "indices": 4,
                        "material": 0,
                        "targets": [{"POSITION": 5}],
                    }
                ],
            }
        ],
        "materials": [
            {
                "name": "PBRMat",
                "doubleSided": True,
                "alphaMode": "MASK",
                "alphaCutoff": 0.4,
                "pbrMetallicRoughness": {
                    "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
                    "baseColorTexture": {"index": 0},
                    "metallicFactor": 0.8,
                    "roughnessFactor": 0.3,
                },
            }
        ],
        "textures": [{"sampler": 0, "source": 0}],
        "samplers": [{"wrapS": 33071, "wrapT": 33648, "magFilter": 9728}],
        "images": images,
        "animations": [
            {
                "name": "Action0",
                "samplers": [
                    {"input": 9, "output": 10, "interpolation": "LINEAR"},
                    {"input": 9, "output": 11, "interpolation": "CUBICSPLINE"},
                ],
                "channels": [
                    {"sampler": 0, "target": {"node": 2, "path": "translation"}},
                    {"sampler": 1, "target": {"node": 0, "path": "weights"}},
                ],
            }
        ],
        "accessors": accessors,
        "bufferViews": bb.buffer_views,
        "buffers": [{"byteLength": len(bb.buf)}],
    }

    if as_glb:
        out_path = os.path.join(out_dir, "rigged_morphed.glb")
        with open(out_path, "wb") as f:
            f.write(pack_glb(gltf, bytes(bb.buf), extra_chunk=b"EXTRADATA"))
        return out_path

    bin_name = "rigged_morphed.bin"
    with open(os.path.join(out_dir, bin_name), "wb") as bf:
        bf.write(bb.buf)
    gltf["buffers"][0]["uri"] = bin_name
    out_path = os.path.join(out_dir, "rigged_morphed.gltf")
    with open(out_path, "w", encoding="utf-8") as gf:
        json.dump(gltf, gf, indent=2)
    return out_path
