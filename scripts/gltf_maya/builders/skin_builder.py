"""Maya skinCluster builder for glTF 2.0 skins and inverseBindMatrices."""

from __future__ import annotations

from typing import Dict, List

import maya.api.OpenMaya as om2
import maya.api.OpenMayaAnim as oma2
import maya.cmds as cmds
import numpy as np

from ..core.accessor import read_accessor
from ..core.types import GLTFDocument
from .mesh_builder import BuiltPrimitive
from .scene_builder import SceneBuildResult
from .utils import dag_full_path, mat4x4_cols_to_maya, sanitize_maya_name

_WEIGHT_CHUNK_SIZE = 8192


def build_skins(
    doc: GLTFDocument,
    scene_res: SceneBuildResult,
    primitives: List[BuiltPrimitive],
) -> List[str]:
    """Bind Maya skinClusters to all skinned primitives using glTF joints and inverseBindMatrices."""
    created_clusters: List[str] = []
    ibm_cache: Dict[int, np.ndarray] = {}

    for bp in primitives:
        if bp.skin_index is None or bp.shape_mobj is None:
            continue
        if not bp.joints_sets or not bp.weights_sets:
            continue

        skin_idx = bp.skin_index
        if skin_idx < 0 or skin_idx >= len(doc.skins):
            continue

        skin_def = doc.skins[skin_idx]
        joint_node_indices = [int(j) for j in skin_def.get("joints", [])]
        if not joint_node_indices:
            continue

        # Deduplicate joint paths while preserving glTF joint slot -> unique column mapping.
        unique_joint_paths: List[str] = []
        path_to_unique_col: Dict[str, int] = {}
        slot_to_unique_col: Dict[int, int] = {}
        for slot_idx, j_node in enumerate(joint_node_indices):
            jp = scene_res.get_dag_path(j_node)
            if jp is None:
                continue
            if jp not in path_to_unique_col:
                path_to_unique_col[jp] = len(unique_joint_paths)
                unique_joint_paths.append(jp)
            slot_to_unique_col[slot_idx] = path_to_unique_col[jp]

        if not unique_joint_paths:
            continue

        shape_path = dag_full_path(bp.shape_mobj)
        num_joints = len(joint_node_indices)
        num_unique_joints = len(unique_joint_paths)
        max_influences = max(4, 4 * len(bp.joints_sets))
        skin_name = sanitize_maya_name(skin_def.get("name"), f"skinCluster_{skin_idx}")

        sc_node = cmds.skinCluster(
            *unique_joint_paths,
            shape_path,
            toSelectedBones=True,
            bindMethod=0,
            skinMethod=0,
            normalizeWeights=1,
            maximumInfluences=max_influences,
            obeyMaxInfluences=False,
            name=skin_name,
        )[0]
        created_clusters.append(sc_node)

        sel = om2.MSelectionList()
        sel.add(sc_node)
        sel.add(shape_path)
        fn_sc = oma2.MFnSkinCluster(sel.getDependNode(0))
        mesh_dag = sel.getDagPath(1)

        inf_dags = fn_sc.influenceObjects()
        path_to_inf_idx: Dict[str, int] = {}
        for i in range(len(inf_dags)):
            path_to_inf_idx[inf_dags[i].fullPathName()] = int(
                fn_sc.indexForInfluenceObject(inf_dags[i])
            )

        if skin_idx not in ibm_cache:
            if "inverseBindMatrices" in skin_def:
                ibms_raw = read_accessor(
                    doc, int(skin_def["inverseBindMatrices"]), normalize_if_requested=False
                )
                if not np.all(np.isfinite(ibms_raw)):
                    ibms_raw = np.nan_to_num(ibms_raw, nan=0.0, posinf=0.0, neginf=0.0)
                ibm_cache[skin_idx] = ibms_raw
            else:
                ibm_cache[skin_idx] = np.broadcast_to(
                    np.eye(4, dtype=np.float32), (num_joints, 4, 4)
                ).copy()

        ibms = ibm_cache[skin_idx]
        unique_col_to_inf_idx: List[int] = []
        valid_unique_cols: List[int] = []
        for u_col, jp in enumerate(unique_joint_paths):
            if jp in path_to_inf_idx:
                unique_col_to_inf_idx.append(path_to_inf_idx[jp])
                valid_unique_cols.append(u_col)

        if not unique_col_to_inf_idx:
            continue

        # Set bindPreMatrix for each unique joint using its first matching glTF joint slot.
        assigned_inf: set[int] = set()
        for slot_idx, u_col in slot_to_unique_col.items():
            jp = unique_joint_paths[u_col]
            if jp not in path_to_inf_idx:
                continue
            inf_idx = path_to_inf_idx[jp]
            if inf_idx in assigned_inf:
                continue
            assigned_inf.add(inf_idx)
            if slot_idx < len(ibms):
                m_maya = mat4x4_cols_to_maya(
                    ibms[slot_idx], scale_factor=scene_res.effective_scale
                )
                cmds.setAttr(f"{sc_node}.bindPreMatrix[{inf_idx}]", list(m_maya), type="matrix")

        # Lookup table mapping glTF joint slot index -> unique joint column (or -1 if missing)
        slot_lut = np.full(num_joints, -1, dtype=np.int32)
        for slot_idx, u_col in slot_to_unique_col.items():
            slot_lut[slot_idx] = u_col

        fn_mesh = om2.MFnMesh(mesh_dag)
        num_verts = fn_mesh.numVertices
        inf_array = om2.MIntArray(unique_col_to_inf_idx)
        valid_col_arr = np.asarray(valid_unique_cols, dtype=np.int64)

        # Apply skin weights in bounded vertex chunks to avoid multi-GB allocations on large meshes.
        for start in range(0, num_verts, _WEIGHT_CHUNK_SIZE):
            end = min(start + _WEIGHT_CHUNK_SIZE, num_verts)
            chunk_len = end - start
            chunk_weights = np.zeros((chunk_len, num_unique_joints), dtype=np.float64)

            for j_arr, w_arr in zip(bp.joints_sets, bp.weights_sets):
                if start >= len(j_arr) or start >= len(w_arr):
                    continue
                j_slice = j_arr[start:min(end, len(j_arr))]
                w_slice = w_arr[start:min(end, len(w_arr))]
                rows = min(len(j_slice), len(w_slice))
                for k in range(j_slice.shape[1]):
                    j_col = j_slice[:rows, k]
                    w_col = w_slice[:rows, k]
                    in_range = (j_col >= 0) & (j_col < num_joints) & (w_col > 0.0)
                    v_local = np.nonzero(in_range)[0]
                    if len(v_local) == 0:
                        continue
                    u_cols = slot_lut[j_col[v_local]]
                    valid_u = u_cols >= 0
                    if np.any(valid_u):
                        np.add.at(
                            chunk_weights,
                            (v_local[valid_u], u_cols[valid_u]),
                            w_col[v_local[valid_u]],
                        )

            row_sums = chunk_weights.sum(axis=1, keepdims=True)
            nonzero = row_sums[:, 0] > 0.0
            chunk_weights[nonzero] /= row_sums[nonzero]
            zero_rows = ~nonzero
            if np.any(zero_rows):
                chunk_weights[zero_rows, valid_unique_cols[0]] = 1.0

            filtered_chunk = chunk_weights[:, valid_col_arr]
            vert_comp = om2.MFnSingleIndexedComponent().create(om2.MFn.kMeshVertComponent)
            om2.MFnSingleIndexedComponent(vert_comp).addElements(list(range(start, end)))
            flat_weights = om2.MDoubleArray(filtered_chunk.reshape(-1).tolist())
            fn_sc.setWeights(mesh_dag, vert_comp, inf_array, flat_weights, False)

    return created_clusters
