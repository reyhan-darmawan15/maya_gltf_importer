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

        joint_paths: List[str] = []
        valid_joint_indices: List[int] = []
        for j_node in joint_node_indices:
            jp = scene_res.get_dag_path(j_node)
            if jp is not None:
                joint_paths.append(jp)
                valid_joint_indices.append(j_node)

        if not joint_paths:
            continue

        shape_path = dag_full_path(bp.shape_mobj)
        num_joints = len(joint_node_indices)
        max_influences = max(4, 4 * len(bp.joints_sets))
        skin_name = sanitize_maya_name(skin_def.get("name"), f"skinCluster_{skin_idx}")

        # Bind skinCluster to the exact ordered glTF joint list.
        sc_node = cmds.skinCluster(
            *joint_paths,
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

        # Resolve MFnSkinCluster and map joint DAG paths to influence indices.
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

        # Apply inverseBindMatrices directly to bindPreMatrix[inf_idx]
        if skin_idx not in ibm_cache:
            if "inverseBindMatrices" in skin_def:
                ibm_cache[skin_idx] = read_accessor(
                    doc, int(skin_def["inverseBindMatrices"]), normalize_if_requested=False
                )
            else:
                ibm_cache[skin_idx] = np.broadcast_to(
                    np.eye(4, dtype=np.float32), (num_joints, 4, 4)
                ).copy()

        ibms = ibm_cache[skin_idx]
        ordered_inf_indices: List[int] = []
        for slot_idx, j_node in enumerate(joint_node_indices):
            jp = scene_res.get_dag_path(j_node)
            if jp is None or jp not in path_to_inf_idx:
                continue
            inf_idx = path_to_inf_idx[jp]
            ordered_inf_indices.append(inf_idx)
            if slot_idx < len(ibms):
                m_maya = mat4x4_cols_to_maya(
                    ibms[slot_idx], scale_factor=scene_res.effective_scale
                )
                flat16 = list(m_maya)
                cmds.setAttr(f"{sc_node}.bindPreMatrix[{inf_idx}]", flat16, type="matrix")

        # Build dense weight matrix (num_verts, len(joint_node_indices))
        fn_mesh = om2.MFnMesh(mesh_dag)
        num_verts = fn_mesh.numVertices
        weight_matrix = np.zeros((num_verts, num_joints), dtype=np.float64)

        for j_arr, w_arr in zip(bp.joints_sets, bp.weights_sets):
            count = min(num_verts, len(j_arr), len(w_arr))
            for k in range(j_arr.shape[1]):
                j_col = j_arr[:count, k]
                w_col = w_arr[:count, k]
                valid = (w_col > 0.0) & (j_col >= 0) & (j_col < num_joints)
                v_idx = np.nonzero(valid)[0]
                if len(v_idx) > 0:
                    np.add.at(weight_matrix, (v_idx, j_col[v_idx]), w_col[v_idx])

        # Normalize per glTF 2.0 spec §3.7.2.2
        row_sums = weight_matrix.sum(axis=1, keepdims=True)
        nonzero = row_sums[:, 0] > 0.0
        weight_matrix[nonzero] /= row_sums[nonzero]
        # Assign fallback weight 1.0 to joint 0 for any unweighted vertex so Maya remains valid
        zero_rows = ~nonzero
        if np.any(zero_rows):
            weight_matrix[zero_rows, 0] = 1.0

        # Extract columns matching ordered_inf_indices in case any joint node was missing
        valid_slots = [
            slot_idx
            for slot_idx, j_node in enumerate(joint_node_indices)
            if scene_res.get_dag_path(j_node) in path_to_inf_idx
        ]
        filtered_weights = weight_matrix[:, valid_slots]

        vert_comp = om2.MFnSingleIndexedComponent().create(om2.MFn.kMeshVertComponent)
        om2.MFnSingleIndexedComponent(vert_comp).setCompleteData(num_verts)

        inf_array = om2.MIntArray(ordered_inf_indices)
        flat_weights = om2.MDoubleArray(filtered_weights.reshape(-1).tolist())
        fn_sc.setWeights(mesh_dag, vert_comp, inf_array, flat_weights, False)

    return created_clusters
