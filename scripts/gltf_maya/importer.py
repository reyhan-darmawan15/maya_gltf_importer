"""Top-level orchestration for importing a glTF 2.0 (.gltf / .glb) asset into Maya."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import List, Optional

import maya.cmds as cmds

from .builders import (
    BuiltPrimitive,
    MaterialBuilder,
    SceneBuildResult,
    build_animations,
    build_cameras,
    build_lights,
    build_meshes,
    build_scene_hierarchy,
    build_skins,
)
from .builders.utils import resolve_effective_scale
from .core.loader import load_gltf
from .core.types import GLTFDocument
from .options import ImportOptions


@dataclass
class ImportSummary:
    """Result summary returned after importing a glTF 2.0 file."""

    document: GLTFDocument
    scene_result: SceneBuildResult
    primitives: List[BuiltPrimitive] = field(default_factory=list)
    skin_clusters: List[str] = field(default_factory=list)
    anim_curves: List[str] = field(default_factory=list)
    cameras: List[str] = field(default_factory=list)
    lights: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)


def import_gltf(
    file_path: str,
    options: Optional[ImportOptions] = None,
) -> ImportSummary:
    """Load a glTF 2.0 (.gltf or .glb) file and construct all scene objects in Maya."""
    opts = options or ImportOptions()
    doc = load_gltf(file_path)

    effective_scale = resolve_effective_scale(opts.scale_factor, opts.convert_units)
    root_name = os.path.splitext(os.path.basename(doc.source_path))[0]

    prev_undo = cmds.undoInfo(query=True, state=True)
    is_batch = cmds.about(batch=True)
    try:
        if prev_undo:
            cmds.undoInfo(stateWithoutFlush=False)
        if not is_batch:
            cmds.refresh(suspend=True)

        scene_res = build_scene_hierarchy(
            doc=doc,
            options=opts,
            effective_scale=effective_scale,
            root_name=root_name,
        )

        primitives = build_meshes(doc=doc, scene_res=scene_res, options=opts)

        mat_builder = MaterialBuilder(doc=doc, options=opts)
        mat_builder.build_and_assign(primitives)

        skin_clusters: List[str] = []
        if opts.import_skinning:
            skin_clusters = build_skins(doc=doc, scene_res=scene_res, primitives=primitives)

        anim_curves: List[str] = []
        if opts.import_animations:
            anim_curves = build_animations(doc=doc, scene_res=scene_res, primitives=primitives)

        cameras = build_cameras(doc=doc, scene_res=scene_res, options=opts)
        lights = build_lights(doc=doc, scene_res=scene_res, options=opts)
    finally:
        if not is_batch:
            cmds.refresh(suspend=False)
        if prev_undo:
            cmds.undoInfo(stateWithoutFlush=True)

    for warning in doc.warnings:
        cmds.warning(f"[gltf_maya] {warning}")

    return ImportSummary(
        document=doc,
        scene_result=scene_res,
        primitives=primitives,
        skin_clusters=skin_clusters,
        anim_curves=anim_curves,
        cameras=cameras,
        lights=lights,
        warnings=list(doc.warnings),
    )
