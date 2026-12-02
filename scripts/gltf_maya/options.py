"""Import options and MEL option string parsing for Maya glTF 2.0 importer."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


@dataclass
class ImportOptions:
    """Configuration options controlling glTF 2.0 import into Maya."""

    scale_factor: float = 1.0
    convert_units: bool = False
    up_axis: str = "y"
    import_materials: bool = True
    shader_type: str = "standardSurface"
    import_skeleton: bool = True
    import_skinning: bool = True
    import_blendshapes: bool = True
    import_animations: bool = True
    import_cameras: bool = True
    import_lights: bool = True
    group_root: bool = False
    textures_dir: Optional[str] = None
    scene_index: Optional[int] = None

    @classmethod
    def from_option_string(cls, option_string: str) -> "ImportOptions":
        """Parse Maya MPxFileTranslator semicolon-delimited optionString."""
        opts = cls()
        if not option_string:
            return opts

        for raw_item in option_string.split(";"):
            item = raw_item.strip()
            if "=" not in item:
                continue
            key, val = item.split("=", 1)
            key = key.strip()
            val = val.strip()

            if key == "scale":
                try:
                    opts.scale_factor = float(val)
                except ValueError:
                    pass
            elif key == "convertUnits":
                opts.convert_units = _parse_bool(val, opts.convert_units)
            elif key == "upAxis":
                if val.lower() in ("y", "z"):
                    opts.up_axis = val.lower()
            elif key == "materials":
                opts.import_materials = _parse_bool(val, opts.import_materials)
            elif key == "shaderType":
                if val in ("standardSurface", "openPBRSurface"):
                    opts.shader_type = val
            elif key == "skeleton":
                opts.import_skeleton = _parse_bool(val, opts.import_skeleton)
            elif key == "skinning":
                opts.import_skinning = _parse_bool(val, opts.import_skinning)
            elif key == "blendshapes":
                opts.import_blendshapes = _parse_bool(val, opts.import_blendshapes)
            elif key == "animations":
                opts.import_animations = _parse_bool(val, opts.import_animations)
            elif key == "cameras":
                opts.import_cameras = _parse_bool(val, opts.import_cameras)
            elif key == "lights":
                opts.import_lights = _parse_bool(val, opts.import_lights)
            elif key == "groupRoot":
                opts.group_root = _parse_bool(val, opts.group_root)
            elif key == "texturesDir" and val:
                opts.textures_dir = val
            elif key == "sceneIndex":
                try:
                    opts.scene_index = int(val)
                except ValueError:
                    pass

        return opts


def _parse_bool(val: str, default: bool) -> bool:
    low = val.lower()
    if low in ("1", "true", "yes", "on"):
        return True
    if low in ("0", "false", "no", "off"):
        return False
    return default
