"""Shared Maya API utilities for glTF 2.0 builders."""

from __future__ import annotations

import re
from typing import Iterable, Sequence

import maya.api.OpenMaya as om2
import maya.cmds as cmds

_INVALID_NAME_RE = re.compile(r"[^A-Za-z0-9_]")

_MAYA_UNIT_METERS = {
    "mm": 1000.0,
    "millimeter": 1000.0,
    "cm": 100.0,
    "centimeter": 100.0,
    "m": 1.0,
    "meter": 1.0,
    "km": 0.001,
    "kilometer": 0.001,
    "in": 39.37007874015748,
    "inch": 39.37007874015748,
    "ft": 3.280839895013123,
    "foot": 3.280839895013123,
    "yd": 1.0936132983377078,
    "yard": 1.0936132983377078,
}


def sanitize_maya_name(name: str | None, fallback: str = "gltfNode") -> str:
    """Sanitize an arbitrary glTF string into a valid Maya node name."""
    if not name:
        return fallback
    cleaned = _INVALID_NAME_RE.sub("_", name.strip())
    if not cleaned:
        return fallback
    if cleaned[0].isdigit():
        cleaned = f"_{cleaned}"
    return cleaned


def resolve_effective_scale(scale_factor: float, convert_units: bool) -> float:
    """Compute final linear scale factor from glTF meters to Maya scene units."""
    if not convert_units:
        return float(scale_factor)
    unit = str(cmds.currentUnit(q=True, linear=True)).lower()
    return float(scale_factor) * _MAYA_UNIT_METERS.get(unit, 1.0)


def gltf_matrix_to_maya(values: Sequence[float], scale_factor: float = 1.0) -> om2.MMatrix:
    """Convert a 16-element glTF column-major matrix to a Maya row-vector MMatrix."""
    m = [float(v) for v in values]
    if scale_factor != 1.0:
        m[12] *= scale_factor
        m[13] *= scale_factor
        m[14] *= scale_factor
    return om2.MMatrix(m)


def mat4x4_cols_to_maya(mat_cols: Iterable[Sequence[float]], scale_factor: float = 1.0) -> om2.MMatrix:
    """Convert a (4, 4) column-major NumPy matrix to a Maya row-vector MMatrix."""
    flat = [float(v) for col in mat_cols for v in col]
    return gltf_matrix_to_maya(flat, scale_factor=scale_factor)


def dag_full_path(mobj: om2.MObject) -> str:
    """Return the full DAG path string for an MObject."""
    return om2.MDagPath.getAPathTo(mobj).fullPathName()
