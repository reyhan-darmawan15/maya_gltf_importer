"""Maya mesh, curve, point-cloud, UV, vertex-color, and blendShape builder for glTF 2.0."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set

import maya.api.OpenMaya as om2
import maya.cmds as cmds
import numpy as np

from ..core.accessor import read_accessor
from ..core.types import GLTFDocument
from ..options import ImportOptions
from .scene_builder import SceneBuildResult
from .utils import dag_full_path, sanitize_maya_name

# glTF 2.0 primitive modes (section 3.7.2)
MODE_POINTS = 0
MODE_LINES = 1
MODE_LINE_LOOP = 2
MODE_LINE_STRIP = 3
MODE_TRIANGLES = 4
MODE_TRIANGLE_STRIP = 5
MODE_TRIANGLE_FAN = 6


@dataclass
class BuiltPrimitive:
    """Metadata for a single imported glTF primitive in Maya."""

    node_index: int
    mesh_index: int
    primitive_index: int
    transform_mobj: om2.MObject
    shape_mobj: Optional[om2.MObject]
    material_index: Optional[int]
    skin_index: Optional[int]
    joints_sets: List[np.ndarray] = field(default_factory=list)
    weights_sets: List[np.ndarray] = field(default_factory=list)
    blendshape_node: Optional[str] = None
    target_count: int = 0


def build_meshes(
    doc: GLTFDocument,
    scene_res: SceneBuildResult,
    options: ImportOptions,
) -> List[BuiltPrimitive]:
    """Create Maya meshes (and curves/points) for all mesh-bearing nodes in the scene."""
    built: List[BuiltPrimitive] = []
    scale_factor = scene_res.effective_scale

    for node_idx, node_mobj in scene_res.node_mobjs.items():
        node_def = doc.nodes[node_idx]
        if "mesh" not in node_def:
            continue

        mesh_idx = int(node_def["mesh"])
        if mesh_idx < 0 or mesh_idx >= len(doc.meshes):
            continue

        mesh_def = doc.meshes[mesh_idx]
        primitives = mesh_def.get("primitives", [])
        if not primitives:
            continue

        skin_idx = int(node_def["skin"]) if ("skin" in node_def and options.import_skinning) else None
        is_joint = node_idx in scene_res.joint_indices
        mesh_base_name = sanitize_maya_name(
            mesh_def.get("name") or node_def.get("name"),
            f"mesh_{mesh_idx}",
        )

        # Per glTF 2.0 spec §3.7.3.1, skinned meshes ignore the mesh node's own transform
        # and deform purely in the world space of the skeleton.
        default_parent = (
            scene_res.root_mobj
            if (skin_idx is not None or is_joint)
            else node_mobj
        )

        multi_prim = len(primitives) > 1
        for prim_idx, prim_def in enumerate(primitives):
            if not multi_prim and skin_idx is None and not is_joint:
                prim_xf_mobj = node_mobj
            else:
                fn_xf = om2.MFnTransform()
                prim_xf_mobj = (
                    fn_xf.create(default_parent)
                    if default_parent is not None
                    else fn_xf.create()
                )
                suffix = f"_prim{prim_idx}" if multi_prim else "_mesh"
                fn_xf.setName(f"{mesh_base_name}{suffix}")

            mode = int(prim_def.get("mode", MODE_TRIANGLES))
            if mode in (MODE_TRIANGLES, MODE_TRIANGLE_STRIP, MODE_TRIANGLE_FAN):
                bp = _build_triangle_primitive(
                    doc=doc,
                    node_idx=node_idx,
                    mesh_idx=mesh_idx,
                    prim_idx=prim_idx,
                    mesh_def=mesh_def,
                    node_def=node_def,
                    prim_def=prim_def,
                    prim_xf_mobj=prim_xf_mobj,
                    mesh_base_name=mesh_base_name,
                    skin_idx=skin_idx,
                    scale_factor=scale_factor,
                    options=options,
                )
                if bp is not None:
                    built.append(bp)
            elif mode in (MODE_LINES, MODE_LINE_LOOP, MODE_LINE_STRIP):
                _build_line_primitive(
                    doc=doc,
                    prim_def=prim_def,
                    mode=mode,
                    prim_xf_mobj=prim_xf_mobj,
                    mesh_base_name=f"{mesh_base_name}_prim{prim_idx}",
                    scale_factor=scale_factor,
                )
            elif mode == MODE_POINTS:
                _build_point_primitive(
                    doc=doc,
                    prim_def=prim_def,
                    prim_xf_mobj=prim_xf_mobj,
                    mesh_base_name=f"{mesh_base_name}_prim{prim_idx}",
                    scale_factor=scale_factor,
                )

    return built


def _build_triangle_primitive(
    doc: GLTFDocument,
    node_idx: int,
    mesh_idx: int,
    prim_idx: int,
    mesh_def: Dict[str, Any],
    node_def: Dict[str, Any],
    prim_def: Dict[str, Any],
    prim_xf_mobj: om2.MObject,
    mesh_base_name: str,
    skin_idx: Optional[int],
    scale_factor: float,
    options: ImportOptions,
) -> Optional[BuiltPrimitive]:
    attrs = prim_def.get("attributes", {})
    if "POSITION" not in attrs:
        return None

    positions = read_accessor(doc, int(attrs["POSITION"])).astype(np.float64, copy=False)
    if scale_factor != 1.0:
        positions = positions * scale_factor
    num_verts = len(positions)
    if num_verts == 0:
        return None

    if not np.all(np.isfinite(positions)):
        doc.warnings.append(
            f"Mesh {mesh_idx} primitive {prim_idx} contains non-finite vertex positions; clamping."
        )
        positions = np.nan_to_num(positions, nan=0.0, posinf=0.0, neginf=0.0)

    mode = int(prim_def.get("mode", MODE_TRIANGLES))
    if "indices" in prim_def:
        raw_indices = read_accessor(doc, int(prim_def["indices"]), normalize_if_requested=False)
        raw_indices = np.asarray(raw_indices, dtype=np.int64).reshape(-1)
    else:
        raw_indices = np.arange(num_verts, dtype=np.int64)

    triangles = _indices_to_triangles(raw_indices, mode)
    if len(triangles) == 0:
        return None

    # Filter BOTH degenerate triangles AND out-of-range indices (which cause C++ crashes in Maya).
    in_bounds = (
        (triangles[:, 0] >= 0) & (triangles[:, 0] < num_verts)
        & (triangles[:, 1] >= 0) & (triangles[:, 1] < num_verts)
        & (triangles[:, 2] >= 0) & (triangles[:, 2] < num_verts)
    )
    non_degenerate = (
        (triangles[:, 0] != triangles[:, 1])
        & (triangles[:, 1] != triangles[:, 2])
        & (triangles[:, 2] != triangles[:, 0])
    )
    valid_mask = in_bounds & non_degenerate
    if not np.all(valid_mask):
        if not np.all(in_bounds):
            doc.warnings.append(
                f"Mesh {mesh_idx} primitive {prim_idx} had out-of-range triangle indices skipped."
            )
        triangles = triangles[valid_mask]
        if len(triangles) == 0:
            return None

    num_faces = len(triangles)
    poly_counts = [3] * num_faces
    poly_connects = triangles.reshape(-1).tolist()

    points = om2.MPointArray(positions.tolist())

    fn_mesh = om2.MFnMesh()
    shape_mobj = fn_mesh.create(points, poly_counts, poly_connects, parent=prim_xf_mobj)
    shape_name = f"{mesh_base_name}_prim{prim_idx}Shape" if prim_idx > 0 else f"{mesh_base_name}Shape"
    fn_mesh.setName(shape_name)
    shape_path = dag_full_path(shape_mobj)

    # Normals
    if "NORMAL" in attrs:
        normals = read_accessor(doc, int(attrs["NORMAL"])).astype(np.float64, copy=False)
        normals = _fit_vertex_attribute(normals, num_verts, fill=(0.0, 1.0, 0.0))
        if not np.all(np.isfinite(normals)):
            normals = np.nan_to_num(normals, nan=0.0, posinf=0.0, neginf=0.0)
        n_vecs = om2.MVectorArray(normals.tolist())
        fn_mesh.setVertexNormals(n_vecs, list(range(num_verts)))
    else:
        # Per glTF 2.0 spec §3.7.2.1, missing NORMAL requires flat shading.
        num_edges = fn_mesh.numEdges
        if num_edges > 0:
            fn_mesh.setEdgeSmoothings(list(range(num_edges)), [False] * num_edges)
            fn_mesh.cleanupEdgeSmoothing()

    # UVs (TEXCOORD_0 -> map1, TEXCOORD_1 -> TEXCOORD_1, ...; flip V = 1 - V for Maya)
    texcoord_keys = sorted(
        (k for k in attrs if k.startswith("TEXCOORD_")),
        key=lambda s: int(s.split("_", 1)[1]),
    )
    for tc_key in texcoord_keys:
        tc_idx = int(tc_key.split("_", 1)[1])
        uvs = read_accessor(doc, int(attrs[tc_key])).astype(np.float32, copy=False)
        if len(uvs) == 0:
            continue
        uvs = _fit_vertex_attribute(uvs, num_verts, fill=(0.0, 0.0))
        if not np.all(np.isfinite(uvs)):
            uvs = np.nan_to_num(uvs, nan=0.0, posinf=0.0, neginf=0.0)
        uv_set_name = "map1" if tc_idx == 0 else tc_key
        if tc_idx > 0:
            fn_mesh.createUVSet(uv_set_name)
        u_arr = uvs[:, 0].tolist()
        v_arr = (1.0 - uvs[:, 1]).tolist()
        fn_mesh.setUVs(u_arr, v_arr, uv_set_name)
        fn_mesh.assignUVs(poly_counts, poly_connects, uv_set_name)

    # Vertex Colors (COLOR_0, COLOR_1, ...)
    color_keys = sorted(
        (k for k in attrs if k.startswith("COLOR_")),
        key=lambda s: int(s.split("_", 1)[1]),
    )
    for col_key in color_keys:
        cols = read_accessor(doc, int(attrs[col_key])).astype(np.float32, copy=False)
        if len(cols) == 0:
            continue
        if cols.shape[1] == 3:
            alphas = np.ones((len(cols), 1), dtype=np.float32)
            cols = np.hstack([cols, alphas])
        cols = _fit_vertex_attribute(cols, num_verts, fill=(1.0, 1.0, 1.0, 1.0))
        if not np.all(np.isfinite(cols)):
            cols = np.nan_to_num(cols, nan=1.0, posinf=1.0, neginf=1.0)
        cset_name = f"colorSet{col_key.split('_', 1)[1]}"
        fn_mesh.createColorSet(cset_name, True)
        m_colors = om2.MColorArray(cols.tolist())
        fn_mesh.setColors(m_colors, cset_name)
        fn_mesh.assignColors(list(range(num_verts)), cset_name)

    # Morph Targets -> Maya BlendShape (direct OpenMaya delta plug injection, zero temp meshes)
    blendshape_node: Optional[str] = None
    targets = prim_def.get("targets", [])
    if options.import_blendshapes and targets:
        blendshape_node = _build_blendshapes(
            doc=doc,
            mesh_def=mesh_def,
            node_def=node_def,
            num_verts=num_verts,
            shape_path=shape_path,
            mesh_base_name=f"{mesh_base_name}_prim{prim_idx}",
            targets=targets,
            scale_factor=scale_factor,
        )

    # Collect skinning attributes if present
    joints_sets: List[np.ndarray] = []
    weights_sets: List[np.ndarray] = []
    if skin_idx is not None:
        set_idx = 0
        while f"JOINTS_{set_idx}" in attrs and f"WEIGHTS_{set_idx}" in attrs:
            j_arr = read_accessor(
                doc, int(attrs[f"JOINTS_{set_idx}"]), normalize_if_requested=False
            )
            w_arr = read_accessor(
                doc, int(attrs[f"WEIGHTS_{set_idx}"]), normalize_if_requested=True
            ).astype(np.float64, copy=False)
            if not np.all(np.isfinite(w_arr)):
                w_arr = np.nan_to_num(w_arr, nan=0.0, posinf=0.0, neginf=0.0)
            joints_sets.append(np.asarray(j_arr, dtype=np.int32))
            weights_sets.append(w_arr)
            set_idx += 1

    mat_idx = int(prim_def["material"]) if "material" in prim_def else None

    return BuiltPrimitive(
        node_index=node_idx,
        mesh_index=mesh_idx,
        primitive_index=prim_idx,
        transform_mobj=prim_xf_mobj,
        shape_mobj=shape_mobj,
        material_index=mat_idx,
        skin_index=skin_idx,
        joints_sets=joints_sets,
        weights_sets=weights_sets,
        blendshape_node=blendshape_node,
        target_count=len(targets),
    )


def _fit_vertex_attribute(arr: np.ndarray, num_verts: int, fill: tuple) -> np.ndarray:
    """Ensure a per-vertex attribute array has exactly `num_verts` rows."""
    if len(arr) == num_verts:
        return arr
    if len(arr) > num_verts:
        return arr[:num_verts]
    pad = np.broadcast_to(np.asarray(fill, dtype=arr.dtype), (num_verts - len(arr), len(fill)))
    return np.vstack([arr, pad])


def _indices_to_triangles(indices: np.ndarray, mode: int) -> np.ndarray:
    """Convert raw primitive vertex indices to (N, 3) triangle indices with glTF CCW winding."""
    n = len(indices)
    if mode == MODE_TRIANGLES:
        tri_count = n // 3
        if tri_count == 0:
            return np.empty((0, 3), dtype=np.int64)
        return indices[: tri_count * 3].reshape(tri_count, 3)

    if mode == MODE_TRIANGLE_STRIP:
        if n < 3:
            return np.empty((0, 3), dtype=np.int64)
        i = np.arange(n - 2, dtype=np.int64)
        even = (i % 2) == 0
        tris = np.empty((n - 2, 3), dtype=np.int64)
        tris[:, 0] = indices[i]
        tris[:, 1] = np.where(even, indices[i + 1], indices[i + 2])
        tris[:, 2] = np.where(even, indices[i + 2], indices[i + 1])
        return tris

    if mode == MODE_TRIANGLE_FAN:
        if n < 3:
            return np.empty((0, 3), dtype=np.int64)
        i = np.arange(1, n - 1, dtype=np.int64)
        tris = np.empty((len(i), 3), dtype=np.int64)
        tris[:, 0] = indices[0]
        tris[:, 1] = indices[i]
        tris[:, 2] = indices[i + 1]
        return tris

    return np.empty((0, 3), dtype=np.int64)


def _build_blendshapes(
    doc: GLTFDocument,
    mesh_def: Dict[str, Any],
    node_def: Dict[str, Any],
    num_verts: int,
    shape_path: str,
    mesh_base_name: str,
    targets: List[Dict[str, Any]],
    scale_factor: float,
) -> Optional[str]:
    """Create a blendShape deformer using direct OpenMaya target delta plugs."""
    target_names_extra = mesh_def.get("extras", {}).get("targetNames", [])
    weights = node_def.get("weights", mesh_def.get("weights", []))

    bs_node = cmds.blendShape(shape_path, name=f"{mesh_base_name}_blendShape")[0]
    sel = om2.MSelectionList()
    sel.add(bs_node)
    fn_bs = om2.MFnDependencyNode(sel.getDependNode(0))
    input_target_plug = fn_bs.findPlug("inputTarget", False).elementByLogicalIndex(0)
    group_array_plug = input_target_plug.child(0)  # inputTargetGroup
    weight_array_plug = fn_bs.findPlug("weight", False)

    used_aliases: Set[str] = set()
    for t_idx, target in enumerate(targets):
        if "POSITION" in target:
            delta_pos = read_accessor(doc, int(target["POSITION"])).astype(np.float64, copy=False)
            delta_pos = _fit_vertex_attribute(delta_pos, num_verts, fill=(0.0, 0.0, 0.0))
            if scale_factor != 1.0:
                delta_pos = delta_pos * scale_factor
            if not np.all(np.isfinite(delta_pos)):
                delta_pos = np.nan_to_num(delta_pos, nan=0.0, posinf=0.0, neginf=0.0)

            nz_mask = np.any(delta_pos != 0.0, axis=1)
            nz_indices = np.nonzero(nz_mask)[0]
            if len(nz_indices) > 0:
                nz_deltas = delta_pos[nz_indices]
            else:
                nz_indices = np.array([0], dtype=np.int64)
                nz_deltas = np.array([[0.0, 0.0, 0.0]], dtype=np.float64)
        else:
            nz_indices = np.array([0], dtype=np.int64)
            nz_deltas = np.array([[0.0, 0.0, 0.0]], dtype=np.float64)

        item_plug = (
            group_array_plug.elementByLogicalIndex(t_idx)
            .child(0)  # inputTargetItem
            .elementByLogicalIndex(6000)
        )

        pt_data = om2.MFnPointArrayData().create(om2.MPointArray(nz_deltas.tolist()))
        comp = om2.MFnSingleIndexedComponent().create(om2.MFn.kMeshVertComponent)
        om2.MFnSingleIndexedComponent(comp).addElements(nz_indices.tolist())
        fn_clist = om2.MFnComponentListData()
        clist_data = fn_clist.create()
        fn_clist.add(comp)

        for child_i in range(item_plug.numChildren()):
            ch = item_plug.child(child_i)
            ch_name = ch.name()
            if "inputPointsTarget" in ch_name:
                ch.setMObject(pt_data)
            elif "inputComponentsTarget" in ch_name:
                ch.setMObject(clist_data)

        w_plug = weight_array_plug.elementByLogicalIndex(t_idx)
        w_plug.setFloat(float(weights[t_idx]) if t_idx < len(weights) else 0.0)

        raw_t_name = (
            str(target_names_extra[t_idx])
            if t_idx < len(target_names_extra)
            else f"target_{t_idx}"
        )
        t_alias = sanitize_maya_name(raw_t_name, f"target_{t_idx}")
        if t_alias in used_aliases:
            t_alias = f"{t_alias}_{t_idx}"
        used_aliases.add(t_alias)
        try:
            cmds.aliasAttr(t_alias, f"{bs_node}.w[{t_idx}]")
        except RuntimeError:
            pass

    return bs_node


def _build_line_primitive(
    doc: GLTFDocument,
    prim_def: Dict[str, Any],
    mode: int,
    prim_xf_mobj: om2.MObject,
    mesh_base_name: str,
    scale_factor: float,
) -> None:
    attrs = prim_def.get("attributes", {})
    if "POSITION" not in attrs:
        return
    positions = read_accessor(doc, int(attrs["POSITION"])).astype(np.float64, copy=False)
    if scale_factor != 1.0:
        positions = positions * scale_factor
    positions = np.nan_to_num(positions, nan=0.0, posinf=0.0, neginf=0.0)
    num_verts = len(positions)
    if num_verts < 2:
        return

    if "indices" in prim_def:
        indices = np.asarray(
            read_accessor(doc, int(prim_def["indices"]), normalize_if_requested=False),
            dtype=np.int64,
        ).reshape(-1)
        indices = indices[(indices >= 0) & (indices < num_verts)]
    else:
        indices = np.arange(num_verts, dtype=np.int64)

    fn_curve = om2.MFnNurbsCurve()
    if mode == MODE_LINES:
        seg_count = len(indices) // 2
        for i in range(seg_count):
            p0 = positions[indices[2 * i]]
            p1 = positions[indices[2 * i + 1]]
            pts = om2.MPointArray([p0.tolist(), p1.tolist()])
            c_mobj = fn_curve.createWithEditPoints(pts, 1, om2.MFnNurbsCurve.kOpen, False, False, False, parent=prim_xf_mobj)
            om2.MFnDagNode(c_mobj).setName(f"{mesh_base_name}_line_{i}Shape")
    else:
        pts_list = [positions[idx].tolist() for idx in indices]
        if mode == MODE_LINE_LOOP and len(pts_list) >= 2:
            pts_list.append(pts_list[0])
        if len(pts_list) >= 2:
            pts = om2.MPointArray(pts_list)
            c_mobj = fn_curve.createWithEditPoints(pts, 1, om2.MFnNurbsCurve.kOpen, False, False, False, parent=prim_xf_mobj)
            om2.MFnDagNode(c_mobj).setName(f"{mesh_base_name}_curveShape")


def _build_point_primitive(
    doc: GLTFDocument,
    prim_def: Dict[str, Any],
    prim_xf_mobj: om2.MObject,
    mesh_base_name: str,
    scale_factor: float,
) -> None:
    attrs = prim_def.get("attributes", {})
    if "POSITION" not in attrs:
        return
    positions = read_accessor(doc, int(attrs["POSITION"])).astype(np.float64, copy=False)
    if scale_factor != 1.0:
        positions = positions * scale_factor
    positions = np.nan_to_num(positions, nan=0.0, posinf=0.0, neginf=0.0)
    if len(positions) == 0:
        return

    parent_path = dag_full_path(prim_xf_mobj)
    pts = [tuple(p.tolist()) for p in positions]
    part_xf, _ = cmds.particle(position=pts, name=f"{mesh_base_name}_points")
    cmds.parent(part_xf, parent_path, relative=True)
