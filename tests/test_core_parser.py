"""Unit tests for pure-Python glTF 2.0 / GLB 2.0 core parser and accessor decoding."""

from __future__ import annotations

import json
import os
import struct
import sys
import tempfile
import unittest

import numpy as np

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_SCRIPTS_DIR = os.path.join(_REPO_ROOT, "scripts")
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

from gltf_maya.core import GLBFormatError, GLTFLoadError, load_gltf, parse_glb, read_accessor  # noqa: E402
from tests.fixtures import create_rigged_morphed_gltf, pack_glb  # noqa: E402


class TestGLTFParser(unittest.TestCase):
    def test_glb_roundtrip_and_unknown_chunk_skip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            glb_path = create_rigged_morphed_gltf(tmp, as_glb=True)
            doc = load_gltf(glb_path)
            self.assertEqual(doc.asset["version"], "2.0")
            pos = read_accessor(doc, 0)
            self.assertEqual(pos.shape, (3, 3))
            np.testing.assert_allclose(pos[1], [1.0, 0.0, 0.0])
            # Normalized UNSIGNED_SHORT weights
            w0 = read_accessor(doc, 7)
            np.testing.assert_allclose(w0[0], [1.0, 0.0, 0.0, 0.0], atol=1e-5)
            np.testing.assert_allclose(w0[1, :2].sum(), 1.0, atol=1e-4)

    def test_gltf_external_bin_and_data_uri_image(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            gltf_path = create_rigged_morphed_gltf(tmp, as_glb=False)
            doc = load_gltf(gltf_path)
            self.assertEqual(len(doc.buffers), 1)
            self.assertTrue(doc.images[0]["uri"].startswith("data:image/png;base64,"))

    def test_interleaved_strided_and_sparse_and_mat3_padding(self) -> None:
        # Interleaved buffer: 2 vertices, stride = 20 bytes (VEC3 float + VEC2 uint16 norm + 4B pad)
        raw = bytearray()
        raw.extend(struct.pack("<3f2H4x", 1.0, 2.0, 3.0, 65535, 0))
        raw.extend(struct.pack("<3f2H4x", 4.0, 5.0, 6.0, 0, 65535))

        # Sparse indices (uint8): [1], values VEC3 float: [10, 20, 30]
        sp_idx_off = len(raw)
        raw.extend(struct.pack("<B3x", 1))
        sp_val_off = len(raw)
        raw.extend(struct.pack("<3f", 10.0, 20.0, 30.0))

        # MAT3 UNSIGNED_BYTE (3 columns, each padded to 4 bytes -> 12 bytes total)
        mat3_off = len(raw)
        raw.extend(struct.pack("<3Bx 3Bx 3Bx", 1, 2, 3, 4, 5, 6, 7, 8, 9))

        gltf = {
            "asset": {"version": "2.0"},
            "buffers": [{"byteLength": len(raw)}],
            "bufferViews": [
                {"buffer": 0, "byteOffset": 0, "byteLength": 40, "byteStride": 20},
                {"buffer": 0, "byteOffset": sp_idx_off, "byteLength": 1},
                {"buffer": 0, "byteOffset": sp_val_off, "byteLength": 12},
                {"buffer": 0, "byteOffset": mat3_off, "byteLength": 12},
            ],
            "accessors": [
                {
                    "bufferView": 0,
                    "byteOffset": 0,
                    "componentType": 5126,
                    "count": 2,
                    "type": "VEC3",
                    "sparse": {
                        "count": 1,
                        "indices": {"bufferView": 1, "componentType": 5121},
                        "values": {"bufferView": 2},
                    },
                },
                {
                    "bufferView": 0,
                    "byteOffset": 12,
                    "componentType": 5123,
                    "count": 2,
                    "type": "VEC2",
                    "normalized": True,
                },
                {
                    "bufferView": 3,
                    "componentType": 5121,
                    "count": 1,
                    "type": "MAT3",
                },
            ],
        }

        with tempfile.TemporaryDirectory() as tmp:
            glb_path = os.path.join(tmp, "test.glb")
            with open(glb_path, "wb") as f:
                f.write(pack_glb(gltf, bytes(raw)))
            doc = load_gltf(glb_path)

            pos = read_accessor(doc, 0)
            np.testing.assert_allclose(pos[0], [1.0, 2.0, 3.0])
            np.testing.assert_allclose(pos[1], [10.0, 20.0, 30.0])

            uv = read_accessor(doc, 1)
            np.testing.assert_allclose(uv, [[1.0, 0.0], [0.0, 1.0]], atol=1e-5)

            mat3 = read_accessor(doc, 2)
            np.testing.assert_array_equal(mat3[0], [[1, 2, 3], [4, 5, 6], [7, 8, 9]])

    def test_invalid_glb_and_draco_errors(self) -> None:
        with self.assertRaises(GLBFormatError):
            parse_glb(b"NOT_GLTF_HEADER")

        with tempfile.TemporaryDirectory() as tmp:
            bad_gltf = os.path.join(tmp, "draco.gltf")
            with open(bad_gltf, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "asset": {"version": "2.0"},
                        "extensionsRequired": ["KHR_draco_mesh_compression"],
                    },
                    f,
                )
            with self.assertRaises(GLTFLoadError):
                load_gltf(bad_gltf)


if __name__ == "__main__":
    unittest.main()
