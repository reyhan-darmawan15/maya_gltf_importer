"""Maya camera and KHR_lights_punctual builders for glTF 2.0 nodes."""

from __future__ import annotations

import math
from typing import Any, Dict, List

import maya.cmds as cmds

from ..core.types import GLTFDocument
from ..options import ImportOptions
from .scene_builder import SceneBuildResult
from .utils import sanitize_maya_name


def build_cameras(
    doc: GLTFDocument,
    scene_res: SceneBuildResult,
    options: ImportOptions,
) -> List[str]:
    """Create Maya camera shapes for glTF nodes referencing gltf.cameras."""
    if not options.import_cameras or not doc.cameras:
        return []

    created: List[str] = []
    for node_idx in scene_res.node_mobjs:
        node_def = doc.nodes[node_idx]
        if "camera" not in node_def:
            continue
        cam_idx = int(node_def["camera"])
        if cam_idx < 0 or cam_idx >= len(doc.cameras):
            continue

        node_path = scene_res.get_dag_path(node_idx)
        if node_path is None:
            continue

        cam_def = doc.cameras[cam_idx]
        cam_name = sanitize_maya_name(cam_def.get("name"), f"gltfCamera_{cam_idx}")
        cam_xf, cam_shape = cmds.camera(name=cam_name)
        cmds.parent(cam_xf, node_path, relative=True)
        # Keep transform identity under node_path (glTF and Maya cameras both face -Z).
        created.append(cam_shape)

        cam_type = str(cam_def.get("type", "perspective")).lower()
        if cam_type == "perspective":
            persp = cam_def.get("perspective", {})
            yfov = float(persp.get("yfov", math.radians(45.0)))
            znear = float(persp.get("znear", 0.1))
            zfar = persp.get("zfar")
            aspect = persp.get("aspectRatio")

            v_aperture_in = cmds.getAttr(f"{cam_shape}.verticalFilmAperture")
            v_aperture_mm = v_aperture_in * 25.4
            focal_mm = v_aperture_mm / (2.0 * math.tan(max(min(yfov, math.pi - 1e-3), 1e-4) * 0.5))
            if math.isfinite(focal_mm):
                cmds.setAttr(f"{cam_shape}.focalLength", max(focal_mm, 1.0))
            if aspect is not None and math.isfinite(float(aspect)) and float(aspect) > 0.0:
                cmds.setAttr(f"{cam_shape}.horizontalFilmAperture", v_aperture_in * float(aspect))

            near_val = max(znear * scene_res.effective_scale, 0.001)
            if not math.isfinite(near_val):
                near_val = 0.1
            near_val = min(near_val, 1e29)
            cmds.setAttr(f"{cam_shape}.nearClipPlane", near_val)
            if zfar is not None:
                far_val = float(zfar) * scene_res.effective_scale
                if math.isfinite(far_val):
                    far_val = min(max(far_val, near_val + 0.001), 1e30)
                    cmds.setAttr(f"{cam_shape}.farClipPlane", far_val)
        elif cam_type == "orthographic":
            ortho = cam_def.get("orthographic", {})
            xmag = float(ortho.get("xmag", 1.0))
            znear = float(ortho.get("znear", 0.1))
            zfar = float(ortho.get("zfar", 1000.0))
            cmds.setAttr(f"{cam_shape}.orthographic", True)
            ortho_w = max(abs(xmag) * 2.0 * scene_res.effective_scale, 1e-4)
            if math.isfinite(ortho_w):
                cmds.setAttr(f"{cam_shape}.orthographicWidth", min(ortho_w, 1e30))
            near_val = max(znear * scene_res.effective_scale, 0.001)
            if not math.isfinite(near_val):
                near_val = 0.1
            near_val = min(near_val, 1e29)
            cmds.setAttr(f"{cam_shape}.nearClipPlane", near_val)
            far_val = float(zfar) * scene_res.effective_scale
            if math.isfinite(far_val):
                far_val = min(max(far_val, near_val + 0.001), 1e30)
                cmds.setAttr(f"{cam_shape}.farClipPlane", far_val)

    return created


def build_lights(
    doc: GLTFDocument,
    scene_res: SceneBuildResult,
    options: ImportOptions,
) -> List[str]:
    """Create Maya lights for nodes using the KHR_lights_punctual extension."""
    if not options.import_lights:
        return []

    khr_lights = doc.extensions.get("KHR_lights_punctual", {}).get("lights", [])
    if not khr_lights:
        return []

    created: List[str] = []
    for node_idx in scene_res.node_mobjs:
        node_def = doc.nodes[node_idx]
        light_ext = node_def.get("extensions", {}).get("KHR_lights_punctual")
        if not light_ext or "light" not in light_ext:
            continue

        light_idx = int(light_ext["light"])
        if light_idx < 0 or light_idx >= len(khr_lights):
            continue

        node_path = scene_res.get_dag_path(node_idx)
        if node_path is None:
            continue

        light_def: Dict[str, Any] = khr_lights[light_idx]
        light_type = str(light_def.get("type", "point")).lower()
        light_name = sanitize_maya_name(light_def.get("name"), f"gltfLight_{light_idx}")
        color = light_def.get("color", [1.0, 1.0, 1.0])
        intensity = float(light_def.get("intensity", 1.0))

        if light_type == "directional":
            light_shape = cmds.directionalLight(name=light_name)
        elif light_type == "spot":
            spot = light_def.get("spot", {})
            inner = float(spot.get("innerConeAngle", 0.0))
            outer = float(spot.get("outerConeAngle", math.pi * 0.25))
            outer = max(outer, inner)
            cone_deg = math.degrees(outer * 2.0)
            penumbra_deg = -math.degrees(outer - inner)
            light_shape = cmds.spotLight(name=light_name, coneAngle=cone_deg)
            cmds.setAttr(f"{light_shape}.penumbraAngle", penumbra_deg)
        else:
            light_shape = cmds.pointLight(name=light_name)

        light_xf = cmds.listRelatives(light_shape, parent=True, fullPath=True)[0]
        cmds.parent(light_xf, node_path, relative=True)
        cmds.setAttr(
            f"{light_shape}.color",
            float(color[0]),
            float(color[1]),
            float(color[2]),
            type="double3",
        )
        cmds.setAttr(f"{light_shape}.intensity", intensity)
        created.append(light_shape)

    return created
