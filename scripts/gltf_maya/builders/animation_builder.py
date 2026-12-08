"""Maya keyframe animation builder for glTF 2.0 animations (STEP, LINEAR, CUBICSPLINE)."""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import maya.api.OpenMaya as om2
import maya.api.OpenMayaAnim as oma2
import maya.cmds as cmds
import numpy as np

from ..core.accessor import read_accessor
from ..core.types import GLTFDocument
from .mesh_builder import BuiltPrimitive
from .scene_builder import SceneBuildResult
from .utils import dag_full_path, sanitize_maya_name

_ROT_STEP_SAMPLE_HZ = 24.0
_MAX_HERMITE_SUBSTEPS = 2400


def build_animations(
    doc: GLTFDocument,
    scene_res: SceneBuildResult,
    primitives: List[BuiltPrimitive],
) -> List[str]:
    """Create Maya animation curves for glTF animations and adjust playback range."""
    if not doc.animations:
        return []

    node_blendshapes: Dict[int, List[BuiltPrimitive]] = {}
    for bp in primitives:
        if bp.blendshape_node:
            node_blendshapes.setdefault(bp.node_index, []).append(bp)

    created_curves: List[str] = []
    min_time_sec = float("inf")
    max_time_sec = float("-inf")

    for anim_idx, anim_def in enumerate(doc.animations):
        layer_name: Optional[str] = None
        if anim_idx > 0:
            raw_name = sanitize_maya_name(anim_def.get("name"), f"anim_{anim_idx}")
            layer_name = cmds.animLayer(raw_name, override=True)
            cmds.setAttr(f"{layer_name}.mute", True)

        samplers = anim_def.get("samplers", [])
        channels = anim_def.get("channels", [])
        sampler_cache: Dict[int, Tuple[np.ndarray, np.ndarray, str]] = {}

        for ch_def in channels:
            target = ch_def.get("target", {})
            if "node" not in target:
                continue
            node_idx = int(target["node"])
            path = str(target.get("path", ""))
            sampler_idx = int(ch_def["sampler"])
            if sampler_idx < 0 or sampler_idx >= len(samplers):
                continue

            if sampler_idx not in sampler_cache:
                samp = samplers[sampler_idx]
                times = read_accessor(doc, int(samp["input"])).astype(np.float64).reshape(-1)
                values = read_accessor(doc, int(samp["output"])).astype(np.float64)
                if not np.all(np.isfinite(times)):
                    times = np.nan_to_num(times, nan=0.0, posinf=0.0, neginf=0.0)
                if not np.all(np.isfinite(values)):
                    values = np.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0)
                interp = str(samp.get("interpolation", "LINEAR")).upper()
                sampler_cache[sampler_idx] = (times, values, interp)

            times, values, interp = sampler_cache[sampler_idx]
            if len(times) == 0:
                continue

            min_time_sec = min(min_time_sec, float(times[0]))
            max_time_sec = max(max_time_sec, float(times[-1]))

            node_path = scene_res.get_dag_path(node_idx)
            if node_path is None:
                continue

            if path in ("translation", "scale"):
                expected = len(times) * 3 if interp == "CUBICSPLINE" else len(times)
                if len(values) != expected:
                    doc.warnings.append(
                        f"Animation {anim_idx} {path} output count {len(values)} != expected {expected}; skipped."
                    )
                    continue
                scale_mult = scene_res.effective_scale if path == "translation" else 1.0
                attr_prefix = "translate" if path == "translation" else "scale"
                curves = _apply_vec3_channel(
                    node_path=node_path,
                    attr_names=(f"{attr_prefix}X", f"{attr_prefix}Y", f"{attr_prefix}Z"),
                    times=times,
                    values=values * scale_mult,
                    interp=interp,
                    layer_name=layer_name,
                )
                created_curves.extend(curves)

            elif path == "rotation":
                expected = len(times) * 3 if interp == "CUBICSPLINE" else len(times)
                if len(values) != expected:
                    doc.warnings.append(
                        f"Animation {anim_idx} rotation output count {len(values)} != expected {expected}; skipped."
                    )
                    continue
                curves = _apply_rotation_channel(
                    node_path=node_path,
                    times=times,
                    values=values,
                    interp=interp,
                    layer_name=layer_name,
                )
                created_curves.extend(curves)

            elif path == "weights":
                for bp in node_blendshapes.get(node_idx, []):
                    if bp.blendshape_node and bp.target_count > 0:
                        expected = (
                            len(times) * 3 * bp.target_count
                            if interp == "CUBICSPLINE"
                            else len(times) * bp.target_count
                        )
                        if values.size != expected:
                            doc.warnings.append(
                                f"Animation {anim_idx} weights size {values.size} != expected {expected}; skipped."
                            )
                            continue
                        curves = _apply_weights_channel(
                            bs_node=bp.blendshape_node,
                            target_count=bp.target_count,
                            times=times,
                            values=values,
                            interp=interp,
                            layer_name=layer_name,
                        )
                        created_curves.extend(curves)

    if min_time_sec < float("inf") and max_time_sec > float("-inf"):
        start_time = om2.MTime(min_time_sec, om2.MTime.kSeconds).asUnits(om2.MTime.uiUnit())
        end_time = om2.MTime(max_time_sec, om2.MTime.kSeconds).asUnits(om2.MTime.uiUnit())
        if end_time <= start_time:
            end_time = start_time + 1.0
        cmds.playbackOptions(
            minTime=start_time,
            maxTime=end_time,
            animationStartTime=start_time,
            animationEndTime=end_time,
        )

    return created_curves


def _apply_vec3_channel(
    node_path: str,
    attr_names: Tuple[str, str, str],
    times: np.ndarray,
    values: np.ndarray,
    interp: str,
    layer_name: Optional[str],
) -> List[str]:
    created: List[str] = []
    if interp == "CUBICSPLINE":
        # Output has 3 values per keyframe: [inTangent, value, outTangent]
        triplets = values.reshape(len(times), 3, 3)
        for comp_idx, attr in enumerate(attr_names):
            curve = _create_hermite_curve(
                node_path=node_path,
                attr=attr,
                times=times,
                in_tan=triplets[:, 0, comp_idx],
                vals=triplets[:, 1, comp_idx],
                out_tan=triplets[:, 2, comp_idx],
                layer_name=layer_name,
            )
            if curve:
                created.append(curve)
    else:
        pts = values.reshape(len(times), 3)
        tan_type = (
            oma2.MFnAnimCurve.kTangentStep
            if interp == "STEP"
            else oma2.MFnAnimCurve.kTangentLinear
        )
        for comp_idx, attr in enumerate(attr_names):
            curve = _create_simple_curve(
                node_path=node_path,
                attr=attr,
                times=times,
                vals=pts[:, comp_idx],
                tan_type=tan_type,
                layer_name=layer_name,
            )
            if curve:
                created.append(curve)
    return created


def _apply_rotation_channel(
    node_path: str,
    times: np.ndarray,
    values: np.ndarray,
    interp: str,
    layer_name: Optional[str],
) -> List[str]:
    if interp == "CUBICSPLINE":
        # Per glTF 2.0 spec Appendix C, quaternion CUBICSPLINE applies cubic Hermite
        # interpolation in 4D and normalizes the resulting quaternion at each sample.
        sample_times, quats = _sample_cubic_quaternion(times, values.reshape(len(times), 3, 4))
        tan_type = oma2.MFnAnimCurve.kTangentLinear
    else:
        sample_times = times
        quats = values.reshape(len(times), 4)
        tan_type = (
            oma2.MFnAnimCurve.kTangentStep
            if interp == "STEP"
            else oma2.MFnAnimCurve.kTangentLinear
        )

    eulers_rad = _quats_to_continuous_eulers(quats)
    created: List[str] = []
    for comp_idx, attr in enumerate(("rotateX", "rotateY", "rotateZ")):
        curve = _create_simple_curve(
            node_path=node_path,
            attr=attr,
            times=sample_times,
            vals=eulers_rad[:, comp_idx],
            tan_type=tan_type,
            layer_name=layer_name,
        )
        if curve:
            created.append(curve)
    return created


def _apply_weights_channel(
    bs_node: str,
    target_count: int,
    times: np.ndarray,
    values: np.ndarray,
    interp: str,
    layer_name: Optional[str],
) -> List[str]:
    created: List[str] = []
    if interp == "CUBICSPLINE":
        triplets = values.reshape(len(times), 3, target_count)
        for t_idx in range(target_count):
            curve = _create_hermite_curve(
                node_path=bs_node,
                attr=f"w[{t_idx}]",
                times=times,
                in_tan=triplets[:, 0, t_idx],
                vals=triplets[:, 1, t_idx],
                out_tan=triplets[:, 2, t_idx],
                layer_name=layer_name,
            )
            if curve:
                created.append(curve)
    else:
        mat = values.reshape(len(times), target_count)
        tan_type = (
            oma2.MFnAnimCurve.kTangentStep
            if interp == "STEP"
            else oma2.MFnAnimCurve.kTangentLinear
        )
        for t_idx in range(target_count):
            curve = _create_simple_curve(
                node_path=bs_node,
                attr=f"w[{t_idx}]",
                times=times,
                vals=mat[:, t_idx],
                tan_type=tan_type,
                layer_name=layer_name,
            )
            if curve:
                created.append(curve)
    return created


def _create_simple_curve(
    node_path: str,
    attr: str,
    times: Sequence[float],
    vals: Sequence[float],
    tan_type: int,
    layer_name: Optional[str],
) -> Optional[str]:
    if layer_name is not None:
        cmds.animLayer(layer_name, edit=True, attribute=f"{node_path}.{attr}")
        for t_sec, val in zip(times, vals):
            t_ui = om2.MTime(float(t_sec), om2.MTime.kSeconds).asUnits(om2.MTime.uiUnit())
            out_val = math.degrees(float(val)) if attr.startswith("rotate") else float(val)
            cmds.setKeyframe(
                node_path,
                attribute=attr,
                animLayer=layer_name,
                time=t_ui,
                value=out_val,
                inTangentType="stepnext" if tan_type == oma2.MFnAnimCurve.kTangentStep else "linear",
                outTangentType="step" if tan_type == oma2.MFnAnimCurve.kTangentStep else "linear",
            )
        return None

    plug = _find_plug(node_path, attr)
    fn_curve = oma2.MFnAnimCurve()
    curve_obj = fn_curve.create(plug)
    for t_sec, val in zip(times, vals):
        fn_curve.addKey(
            om2.MTime(float(t_sec), om2.MTime.kSeconds),
            float(val),
            tan_type,
            tan_type,
        )
    return om2.MFnDependencyNode(curve_obj).name()


def _create_hermite_curve(
    node_path: str,
    attr: str,
    times: Sequence[float],
    in_tan: np.ndarray,
    vals: np.ndarray,
    out_tan: np.ndarray,
    layer_name: Optional[str],
) -> Optional[str]:
    if layer_name is not None:
        # Sample Hermite curve densely into animLayer
        s_times, s_vals = _sample_hermite_1d(times, in_tan, vals, out_tan)
        return _create_simple_curve(
            node_path, attr, s_times, s_vals, oma2.MFnAnimCurve.kTangentLinear, layer_name
        )

    plug = _find_plug(node_path, attr)
    fn_curve = oma2.MFnAnimCurve()
    curve_obj = fn_curve.create(plug)
    fn_curve.setIsWeighted(True)

    # Convert seconds -> Maya UI time units for tangent dx/dy scaling
    unit_per_sec = om2.MTime(1.0, om2.MTime.kSeconds).asUnits(om2.MTime.uiUnit())
    n = len(times)
    for i in range(n):
        fn_curve.addKey(
            om2.MTime(float(times[i]), om2.MTime.kSeconds),
            float(vals[i]),
            oma2.MFnAnimCurve.kTangentSmooth,
            oma2.MFnAnimCurve.kTangentSmooth,
        )

    for i in range(n):
        fn_curve.setTangentsLocked(i, False)
        fn_curve.setWeightsLocked(i, False)
        if i > 0:
            dt_sec = max(float(times[i]) - float(times[i - 1]), 1e-6)
            dx = dt_sec * unit_per_sec
            dy = float(in_tan[i]) * dt_sec
            fn_curve.setTangent(i, dx, dy, True, convertUnits=False)
        if i < n - 1:
            dt_sec = max(float(times[i + 1]) - float(times[i]), 1e-6)
            dx = dt_sec * unit_per_sec
            dy = float(out_tan[i]) * dt_sec
            fn_curve.setTangent(i, dx, dy, False, convertUnits=False)

    return om2.MFnDependencyNode(curve_obj).name()


def _sample_hermite_1d(
    times: Sequence[float],
    in_tan: np.ndarray,
    vals: np.ndarray,
    out_tan: np.ndarray,
) -> Tuple[List[float], List[float]]:
    out_t: List[float] = []
    out_v: List[float] = []
    for i in range(len(times) - 1):
        t0, t1 = float(times[i]), float(times[i + 1])
        dt = t1 - t0
        steps = min(_MAX_HERMITE_SUBSTEPS, max(2, int(math.ceil(dt * _ROT_STEP_SAMPLE_HZ))))
        for s in range(steps):
            u = s / float(steps)
            u2 = u * u
            u3 = u2 * u
            h00 = 2 * u3 - 3 * u2 + 1
            h10 = u3 - 2 * u2 + u
            h01 = -2 * u3 + 3 * u2
            h11 = u3 - u2
            v = h00 * vals[i] + h10 * dt * out_tan[i] + h01 * vals[i + 1] + h11 * dt * in_tan[i + 1]
            out_t.append(t0 + u * dt)
            out_v.append(float(v))
    out_t.append(float(times[-1]))
    out_v.append(float(vals[-1]))
    return out_t, out_v


def _sample_cubic_quaternion(
    times: Sequence[float], triplets: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    if len(times) <= 1:
        return np.asarray(times, dtype=np.float64), triplets[:, 1, :]

    out_t: List[float] = []
    out_q: List[np.ndarray] = []
    for i in range(len(times) - 1):
        t0, t1 = float(times[i]), float(times[i + 1])
        dt = t1 - t0
        if dt <= 0.0:
            continue
        p0 = triplets[i, 1]
        m0 = triplets[i, 2] * dt
        p1 = triplets[i + 1, 1]
        m1 = triplets[i + 1, 0] * dt
        steps = min(_MAX_HERMITE_SUBSTEPS, max(4, int(math.ceil(dt * _ROT_STEP_SAMPLE_HZ))))
        for s in range(steps):
            u = s / float(steps)
            u2 = u * u
            u3 = u2 * u
            q = (
                (2 * u3 - 3 * u2 + 1) * p0
                + (u3 - 2 * u2 + u) * m0
                + (-2 * u3 + 3 * u2) * p1
                + (u3 - u2) * m1
            )
            norm = float(np.linalg.norm(q))
            if norm > 0.0:
                q = q / norm
            out_t.append(t0 + u * dt)
            out_q.append(q)

    last_q = triplets[-1, 1].copy()
    norm = float(np.linalg.norm(last_q))
    if norm > 0.0:
        last_q /= norm
    out_t.append(float(times[-1]))
    out_q.append(last_q)
    return np.asarray(out_t, dtype=np.float64), np.asarray(out_q, dtype=np.float64)


def _quats_to_continuous_eulers(quats: np.ndarray) -> np.ndarray:
    """Convert XYZW quaternions to continuous unwrapped XYZ Euler angles (radians)."""
    n = len(quats)
    eulers = np.zeros((n, 3), dtype=np.float64)
    prev_q: np.ndarray | None = None
    prev_e: np.ndarray | None = None

    for i in range(n):
        q = quats[i].astype(np.float64, copy=True)
        norm = float(np.linalg.norm(q))
        if norm > 0.0:
            q /= norm
        else:
            q = np.array([0.0, 0.0, 0.0, 1.0])

        if prev_q is not None and float(np.dot(prev_q, q)) < 0.0:
            q = -q
        prev_q = q

        m_quat = om2.MQuaternion(float(q[0]), float(q[1]), float(q[2]), float(q[3]))
        e_rot = m_quat.asEulerRotation()
        curr_e = np.array([e_rot.x, e_rot.y, e_rot.z], dtype=np.float64)

        if prev_e is not None:
            for axis in range(3):
                diff = curr_e[axis] - prev_e[axis]
                diff = (diff + math.pi) % (2.0 * math.pi) - math.pi
                curr_e[axis] = prev_e[axis] + diff

        eulers[i] = curr_e
        prev_e = curr_e

    return eulers


def _find_plug(node_path: str, attr: str) -> om2.MPlug:
    sel = om2.MSelectionList()
    if "[" in attr:
        sel.add(f"{node_path}.{attr}")
        return sel.getPlug(0)
    sel.add(node_path)
    return om2.MFnDependencyNode(sel.getDependNode(0)).findPlug(attr, False)
