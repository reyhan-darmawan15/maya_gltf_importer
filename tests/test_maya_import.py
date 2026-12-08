"""End-to-end Maya 2026 integration tests for the glTF 2.0 importer plugin."""

from __future__ import annotations

import math
import os
import sys
import tempfile
import unittest

import maya.standalone

maya.standalone.initialize(name="python")

import maya.cmds as cmds  # noqa: E402
import maya.mel as mel  # noqa: E402

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

_PLUGIN_PATH = os.path.join(_REPO_ROOT, "plug-ins", "gltf_importer_plugin.py")

from tests.fixtures import create_rigged_morphed_gltf  # noqa: E402


class TestMayaGLTFPlugin(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if not cmds.pluginInfo(_PLUGIN_PATH, query=True, loaded=True):
            cmds.loadPlugin(_PLUGIN_PATH)

    def setUp(self) -> None:
        cmds.file(new=True, force=True)

    def test_translator_registered_for_import_dialog(self) -> None:
        translators = cmds.translator(query=True, list=True)
        self.assertIn("glTF 2.0", translators)
        self.assertEqual(cmds.translator("glTF 2.0", query=True, filter=True), "*.glb;*.gltf")
        self.assertEqual(cmds.translator("glTF 2.0", query=True, ext=True), "glb")
        self.assertTrue(cmds.translator("glTF 2.0", query=True, readSupport=True))
        self.assertEqual(
            cmds.translator("glTF 2.0", query=True, optionsScript=True),
            "gltfTranslatorOpts",
        )
        mel.eval("source fileDialogFilterTypes.mel;")
        filter_list = mel.eval("buildReadableFileFilterList()")
        self.assertIn("glTF 2.0 ( *.glb *.gltf )", filter_list)

    def test_import_glb_via_maya_file_command(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            glb_path = create_rigged_morphed_gltf(tmp, as_glb=True)
            cmds.file(glb_path, i=True, type="glTF 2.0", ignoreVersion=True)
            self._assert_rigged_morphed_scene()

    def test_import_gltf_via_maya_file_command_and_openpbr(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            gltf_path = create_rigged_morphed_gltf(tmp, as_glb=False)
            cmds.file(
                gltf_path,
                i=True,
                type="glTF 2.0",
                options="shaderType=openPBRSurface;groupRoot=1",
                ignoreVersion=True,
            )
            self._assert_rigged_morphed_scene(expected_shader_type="openPBRSurface")

    def test_options_ui_mel_proc(self) -> None:
        what_is = mel.eval("whatIs gltfTranslatorOpts")
        self.assertIn("Mel procedure", what_is)
        self.assertEqual(mel.eval('gltfTranslatorOpts "" "fileselected" "" ""'), 1)
        if not cmds.about(batch=True):
            win = cmds.window()
            col = cmds.columnLayout()
            ok_post = mel.eval(
                f'gltfTranslatorOpts "{col}" "post" "scale=1.5;shaderType=openPBRSurface;groupRoot=1" "print"'
            )
            self.assertEqual(ok_post, 1)
            mel.eval('global string $gTestGltfOptsOut = "";')
            mel.eval(
                'global proc testGltfOptsCb(string $s) { global string $gTestGltfOptsOut; $gTestGltfOptsOut = $s; }'
            )
            ok_query = mel.eval(f'gltfTranslatorOpts "{col}" "query" "" "testGltfOptsCb"')
            self.assertEqual(ok_query, 1)
            out_str = mel.eval("$gTestGltfOptsOut = $gTestGltfOptsOut;")
            self.assertIn("scale=1.5", out_str)
            self.assertIn("shaderType=openPBRSurface", out_str)
            self.assertIn("groupRoot=1", out_str)
            cmds.deleteUI(win)

    def test_gltf_import_command(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            glb_path = create_rigged_morphed_gltf(tmp, as_glb=True)
            cmds.gltfImport(file=glb_path, scale=2.0)
            # JointTip translation was (0, 1, 0); at scale=2.0 and t=0 it's (0, 2, 0)
            cmds.currentTime(0)
            self.assertAlmostEqual(cmds.getAttr("JointTip.translateY"), 2.0, places=4)

    def _assert_rigged_morphed_scene(self, expected_shader_type: str = "standardSurface") -> None:
        # 1. Verify joints & segmentScaleCompensate=False
        self.assertTrue(cmds.objExists("JointRoot"))
        self.assertTrue(cmds.objExists("JointTip"))
        self.assertFalse(cmds.getAttr("JointRoot.segmentScaleCompensate"))

        # 2. Verify mesh vertices & UV V-flip (v_gltf = 0.25 -> v_maya = 0.75)
        meshes = cmds.ls(type="mesh", noIntermediate=True)
        self.assertEqual(len(meshes), 1)
        mesh_shape = meshes[0]
        self.assertEqual(cmds.polyEvaluate(mesh_shape, vertex=True), 3)
        self.assertEqual(cmds.polyEvaluate(mesh_shape, face=True), 1)

        # At time=0, morph weight is 0.0, JointTip is at (0,1,0) == bind pose
        cmds.currentTime(0)
        p0 = cmds.pointPosition(f"{mesh_shape}.vtx[0]", world=True)
        p1 = cmds.pointPosition(f"{mesh_shape}.vtx[1]", world=True)
        self.assertAlmostEqual(p0[0], 0.0, places=4)
        self.assertAlmostEqual(p1[0], 1.0, places=4)

        _, v_coords = cmds.polyEditUV(f"{mesh_shape}.map[0]", query=True)
        self.assertAlmostEqual(v_coords, 0.75, places=4)

        # 3. Verify skinCluster & bindPreMatrix
        skin_clusters = cmds.ls(type="skinCluster")
        self.assertEqual(len(skin_clusters), 1)
        sc = skin_clusters[0]
        bpm1 = cmds.getAttr(f"{sc}.bindPreMatrix[1]")
        self.assertAlmostEqual(bpm1[13], -1.0, places=4)

        # 4. Verify blendShape + animation at t=1.0s (frame 24 at default 24fps)
        bs_nodes = cmds.ls(type="blendShape")
        self.assertEqual(len(bs_nodes), 1)
        bs = bs_nodes[0]
        cmds.currentTime(24)
        self.assertAlmostEqual(cmds.getAttr("JointTip.translateX"), 2.0, places=4)
        self.assertAlmostEqual(cmds.getAttr(f"{bs}.w[0]"), 0.8, places=4)
        # Vertex 2 is weighted 100% to JointTip (dx=+2.0) and lifted +0.8 in Z by blendShape
        p2_t1 = cmds.pointPosition(f"{mesh_shape}.vtx[2]", world=True)
        self.assertAlmostEqual(p2_t1[0], 2.0, places=3)
        self.assertAlmostEqual(p2_t1[2], 0.8, places=3)

        # 5. Verify material & extracted texture file
        shaders = cmds.ls(type=expected_shader_type)
        self.assertTrue(len(shaders) >= 1)
        file_nodes = cmds.ls(type="file")
        self.assertEqual(len(file_nodes), 1)
        tex_path = cmds.getAttr(f"{file_nodes[0]}.fileTextureName")
        self.assertTrue(os.path.isfile(tex_path))

        # 6. Verify camera & spot light
        cams = [c for c in cmds.ls(type="camera") if "TestPersp" in c]
        self.assertEqual(len(cams), 1)
        lights = cmds.ls(type="spotLight")
        self.assertEqual(len(lights), 1)
        self.assertAlmostEqual(cmds.getAttr(f"{lights[0]}.coneAngle"), 60.0, places=3)
        self.assertAlmostEqual(cmds.getAttr(f"{lights[0]}.penumbraAngle"), -15.0, places=3)

    def test_matrix_node_triangle_strip_and_cubic_rotation(self) -> None:
        import json
        import struct
        from tests.fixtures import BinBuilder, pack_glb

        bb = BinBuilder()
        # Quad as TRIANGLE_STRIP (4 verts)
        pos = struct.pack("<12f", 0, 0, 0, 1, 0, 0, 0, 1, 0, 1, 1, 0)
        # Rotation keyframes 0s -> 1s: identity -> +90deg around Y
        s45 = math.sin(math.radians(45.0))
        c45 = math.cos(math.radians(45.0))
        times = struct.pack("<2f", 0.0, 1.0)
        rot_cubic = struct.pack(
            "<24f",
            0, 0, 0, 0,  0, 0, 0, 1,  0, 0, 0, 0,
            0, 0, 0, 0,  0, s45, 0, c45,  0, 0, 0, 0,
        )
        # Second node tests LINEAR with antipodal quaternion (-q) -> shortest path +90deg
        rot_linear_antipodal = struct.pack("<8f", 0, 0, 0, 1, 0, -s45, 0, -c45)

        bv_pos = bb.add_view(pos, target=34962)
        bv_t = bb.add_view(times)
        bv_r = bb.add_view(rot_cubic)
        bv_rl = bb.add_view(rot_linear_antipodal)

        gltf = {
            "asset": {"version": "2.0"},
            "scene": 0,
            "scenes": [{"nodes": [0, 1]}],
            "nodes": [
                {
                    "name": "MatrixNode",
                    "mesh": 0,
                    # Column-major translation (5, 6, 7)
                    "matrix": [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 5, 6, 7, 1],
                },
                {"name": "LinearRotNode"},
            ],
            "meshes": [
                {
                    "name": "StripMesh",
                    "primitives": [{"attributes": {"POSITION": 0}, "mode": 5}],
                }
            ],
            "animations": [
                {
                    "samplers": [
                        {"input": 1, "output": 2, "interpolation": "CUBICSPLINE"},
                        {"input": 1, "output": 3, "interpolation": "LINEAR"},
                    ],
                    "channels": [
                        {"sampler": 0, "target": {"node": 0, "path": "rotation"}},
                        {"sampler": 1, "target": {"node": 1, "path": "rotation"}},
                    ],
                }
            ],
            "accessors": [
                {"bufferView": bv_pos, "componentType": 5126, "count": 4, "type": "VEC3"},
                {"bufferView": bv_t, "componentType": 5126, "count": 2, "type": "SCALAR"},
                {"bufferView": bv_r, "componentType": 5126, "count": 6, "type": "VEC4"},
                {"bufferView": bv_rl, "componentType": 5126, "count": 2, "type": "VEC4"},
            ],
            "bufferViews": bb.buffer_views,
            "buffers": [{"byteLength": len(bb.buf)}],
        }

        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "strip.glb")
            with open(path, "wb") as f:
                f.write(pack_glb(gltf, bytes(bb.buf)))
            cmds.file(path, i=True, type="glTF 2.0", ignoreVersion=True)

            self.assertAlmostEqual(cmds.getAttr("MatrixNode.translateX"), 5.0, places=4)
            self.assertAlmostEqual(cmds.getAttr("MatrixNode.translateY"), 6.0, places=4)
            self.assertAlmostEqual(cmds.getAttr("MatrixNode.translateZ"), 7.0, places=4)

            meshes = cmds.ls(type="mesh", noIntermediate=True)
            self.assertEqual(cmds.polyEvaluate(meshes[0], face=True), 2)

            cmds.currentTime(24)
            self.assertAlmostEqual(cmds.getAttr("MatrixNode.rotateY"), 90.0, places=2)
            self.assertAlmostEqual(cmds.getAttr("LinearRotNode.rotateY"), 90.0, places=2)

    def test_large_scale_and_crash_guards(self) -> None:
        """Verify chunked skinning (>8192 verts), large spatial scale, out-of-bounds indices, and tiny camera znear."""
        import struct
        import numpy as np
        from tests.fixtures import BinBuilder, pack_glb

        bb = BinBuilder()
        n_verts = 10000  # > _WEIGHT_CHUNK_SIZE (8192) to exercise multi-chunk setWeights
        n_tris = 4000
        pos = np.zeros((n_verts, 3), dtype=np.float32)
        pos[:, 0] = np.arange(n_verts, dtype=np.float32) * 100.0
        pos[:, 1] = (np.arange(n_verts, dtype=np.float32) % 3) * 100.0
        # Inject a NaN vertex position to verify non-finite sanitization
        pos[5, 2] = float("nan")

        idx = np.zeros((n_tris, 3), dtype=np.uint32)
        base = np.arange(n_tris, dtype=np.uint32) * 2
        idx[:, 0] = base % n_verts
        idx[:, 1] = (base + 1) % n_verts
        idx[:, 2] = (base + 2) % n_verts
        # Inject an out-of-range vertex index that previously caused a C++ crash in MFnMesh.create
        idx[0, 2] = n_verts + 500

        j0 = np.zeros((n_verts, 4), dtype=np.uint8)
        j0[:, 1] = 1
        w0 = np.zeros((n_verts, 4), dtype=np.float32)
        w0[:, 0] = 0.25
        w0[:, 1] = 0.75

        ibm = np.broadcast_to(np.eye(4, dtype=np.float32), (3, 4, 4)).copy()

        bv_p = bb.add_view(pos.tobytes(), target=34962)
        bv_i = bb.add_view(idx.reshape(-1).tobytes(), target=34963)
        bv_j = bb.add_view(j0.tobytes(), target=34962)
        bv_w = bb.add_view(w0.tobytes(), target=34962)
        bv_ibm = bb.add_view(ibm.tobytes())

        gltf = {
            "asset": {"version": "2.0"},
            "scene": 0,
            "scenes": [{"nodes": [0, 1, 3]}],
            "nodes": [
                {"name": "BigMeshNode", "mesh": 0, "skin": 0, "scale": [1000.0, 1000.0, 1000.0]},
                {"name": "persp", "children": [2], "scale": [1e4, 1e4, 1e4]},
                {"name": "TipBone", "translation": [0.0, 10.0, 0.0]},
                {"name": "TinyNearCam", "camera": 0},
            ],
            "cameras": [
                {
                    "name": "ClipCam",
                    "type": "perspective",
                    "perspective": {"yfov": 0.8, "znear": 1e-6, "zfar": 1e12},
                }
            ],
            # Intentionally duplicate joint node index 1 to test deduplication
            "skins": [{"joints": [1, 2, 1], "inverseBindMatrices": 4}],
            "meshes": [
                {
                    "name": "ChunkMesh",
                    "primitives": [
                        {
                            "attributes": {"POSITION": 0, "JOINTS_0": 2, "WEIGHTS_0": 3},
                            "indices": 1,
                        }
                    ],
                }
            ],
            "accessors": [
                {"bufferView": bv_p, "componentType": 5126, "count": n_verts, "type": "VEC3"},
                {"bufferView": bv_i, "componentType": 5125, "count": n_tris * 3, "type": "SCALAR"},
                {"bufferView": bv_j, "componentType": 5121, "count": n_verts, "type": "VEC4"},
                {"bufferView": bv_w, "componentType": 5126, "count": n_verts, "type": "VEC4"},
                {"bufferView": bv_ibm, "componentType": 5126, "count": 3, "type": "MAT4"},
            ],
            "bufferViews": bb.buffer_views,
            "buffers": [{"byteLength": len(bb.buf)}],
        }

        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "large_scale.glb")
            with open(path, "wb") as f:
                f.write(pack_glb(gltf, bytes(bb.buf)))
            cmds.file(
                path,
                i=True,
                type="glTF 2.0",
                options="scale=1000.0",
                ignoreVersion=True,
            )

            meshes = cmds.ls(type="mesh", noIntermediate=True)
            self.assertEqual(len(meshes), 1)
            # Out-of-range triangle 0 was skipped, leaving n_tris - 1 faces
            self.assertEqual(cmds.polyEvaluate(meshes[0], face=True), n_tris - 1)
            self.assertEqual(len(cmds.ls(type="skinCluster")), 1)
            cam = [c for c in cmds.ls(type="camera") if "ClipCam" in c][0]
            self.assertGreaterEqual(cmds.getAttr(f"{cam}.nearClipPlane"), 0.001)


if __name__ == "__main__":
    unittest.main()
