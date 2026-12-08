"""Maya scene hierarchy, transform, and joint builder for glTF 2.0 nodes."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set

import maya.api.OpenMaya as om2

from ..core.types import GLTFDocument
from ..options import ImportOptions
from .utils import gltf_matrix_to_maya, sanitize_maya_name


@dataclass
class SceneBuildResult:
    """Mapping from glTF node indices to created Maya DAG objects."""

    root_mobj: Optional[om2.MObject]
    node_mobjs: Dict[int, om2.MObject] = field(default_factory=dict)
    joint_indices: Set[int] = field(default_factory=set)
    effective_scale: float = 1.0

    def get_dag_path(self, node_idx: int) -> Optional[str]:
        mobj = self.node_mobjs.get(node_idx)
        if mobj is None or mobj.isNull():
            return None
        return om2.MDagPath.getAPathTo(mobj).fullPathName()


def build_scene_hierarchy(
    doc: GLTFDocument,
    options: ImportOptions,
    effective_scale: float,
    root_name: str,
) -> SceneBuildResult:
    """Build Maya transforms and joints matching the glTF 2.0 scene graph."""
    joint_indices: Set[int] = set()
    if options.import_skeleton:
        for skin in doc.skins:
            for j_idx in skin.get("joints", []):
                joint_indices.add(int(j_idx))

    root_mobj: Optional[om2.MObject] = None
    if options.group_root:
        fn_root = om2.MFnTransform()
        root_mobj = fn_root.create()
        fn_root.setName(sanitize_maya_name(root_name, "glTF_Root"))
        if options.up_axis == "z":
            fn_root.setRotation(
                om2.MEulerRotation(math.radians(90.0), 0.0, 0.0),
                om2.MSpace.kTransform,
            )

    root_nodes = _select_scene_roots(doc, options.scene_index)
    result = SceneBuildResult(
        root_mobj=root_mobj,
        joint_indices=joint_indices,
        effective_scale=effective_scale,
    )

    visited: Set[int] = set()
    for root_idx in root_nodes:
        _build_node_recursive(
            doc=doc,
            node_idx=root_idx,
            parent_mobj=root_mobj,
            options=options,
            result=result,
            visited=visited,
            is_top_level=True,
        )

    return result


def _select_scene_roots(doc: GLTFDocument, scene_index_override: Optional[int]) -> List[int]:
    scenes = doc.scenes
    if not scenes:
        all_children: Set[int] = set()
        for node in doc.nodes:
            for c in node.get("children", []):
                all_children.add(int(c))
        return [i for i in range(len(doc.nodes)) if i not in all_children]

    idx = scene_index_override if scene_index_override is not None else doc.default_scene
    if idx is None or idx < 0 or idx >= len(scenes):
        idx = 0
    return [int(n) for n in scenes[idx].get("nodes", [])]


def _build_node_recursive(
    doc: GLTFDocument,
    node_idx: int,
    parent_mobj: Optional[om2.MObject],
    options: ImportOptions,
    result: SceneBuildResult,
    visited: Set[int],
    is_top_level: bool,
) -> None:
    if node_idx in visited or node_idx < 0 or node_idx >= len(doc.nodes):
        return
    visited.add(node_idx)

    node_def = doc.nodes[node_idx]
    node_name = sanitize_maya_name(node_def.get("name"), f"node_{node_idx}")
    is_joint = node_idx in result.joint_indices

    if is_joint:
        fn_dag = om2.MFnDagNode()
        mobj = (
            fn_dag.create("joint", node_name, parent_mobj)
            if parent_mobj is not None
            else fn_dag.create("joint", node_name)
        )
        # Disable segmentScaleCompensate so glTF hierarchical scaling matches matrix multiply.
        fn_dep = om2.MFnDependencyNode(mobj)
        if fn_dep.hasAttribute("segmentScaleCompensate"):
            fn_dep.findPlug("segmentScaleCompensate", False).setBool(False)
    else:
        fn_xf = om2.MFnTransform()
        mobj = fn_xf.create(parent_mobj) if parent_mobj is not None else fn_xf.create()
        fn_xf.setName(node_name)

    _apply_node_transform(
        doc=doc,
        node_idx=node_idx,
        mobj=mobj,
        node_def=node_def,
        scale_factor=result.effective_scale,
        rotate_z_up=(is_top_level and not options.group_root and options.up_axis == "z"),
    )

    result.node_mobjs[node_idx] = mobj

    for child_idx in node_def.get("children", []):
        _build_node_recursive(
            doc=doc,
            node_idx=int(child_idx),
            parent_mobj=mobj,
            options=options,
            result=result,
            visited=visited,
            is_top_level=False,
        )


def _apply_node_transform(
    doc: GLTFDocument,
    node_idx: int,
    mobj: om2.MObject,
    node_def: dict,
    scale_factor: float,
    rotate_z_up: bool,
) -> None:
    fn_xf = om2.MFnTransform(mobj)

    if "matrix" in node_def:
        raw_mat = [float(v) for v in node_def["matrix"]]
        if len(raw_mat) != 16 or not all(math.isfinite(v) for v in raw_mat):
            doc.warnings.append(
                f"Node {node_idx} has invalid or non-finite transform matrix; using identity."
            )
            return
        maya_mat = gltf_matrix_to_maya(raw_mat, scale_factor=scale_factor)
        if rotate_z_up:
            rot_x = om2.MEulerRotation(math.radians(90.0), 0.0, 0.0).asMatrix()
            maya_mat = maya_mat * rot_x
        tm = om2.MTransformationMatrix(maya_mat)
        fn_xf.setTransformation(tm)
        return

    translation = node_def.get("translation", [0.0, 0.0, 0.0])
    rotation = node_def.get("rotation", [0.0, 0.0, 0.0, 1.0])
    scale = node_def.get("scale", [1.0, 1.0, 1.0])

    tx, ty, tz = (_finite_or(float(v) * scale_factor, 0.0) for v in translation)
    qx, qy, qz, qw = (_finite_or(float(v), d) for v, d in zip(rotation, (0.0, 0.0, 0.0, 1.0)))
    sx, sy, sz = (_finite_or(float(v), 1.0) for v in scale)

    q_len = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    if q_len > 1e-12:
        qx, qy, qz, qw = qx / q_len, qy / q_len, qz / q_len, qw / q_len
    else:
        qx, qy, qz, qw = 0.0, 0.0, 0.0, 1.0

    quat = om2.MQuaternion(qx, qy, qz, qw)
    t_vec = om2.MVector(tx, ty, tz)

    if rotate_z_up:
        z_up_quat = om2.MEulerRotation(math.radians(90.0), 0.0, 0.0).asQuaternion()
        t_vec = t_vec.rotateBy(z_up_quat)
        quat = quat * z_up_quat

    fn_xf.setTranslation(t_vec, om2.MSpace.kTransform)
    fn_xf.setRotation(quat, om2.MSpace.kTransform)
    fn_xf.setScale([sx, sy, sz])


def _finite_or(val: float, default: float) -> float:
    return val if math.isfinite(val) else default
