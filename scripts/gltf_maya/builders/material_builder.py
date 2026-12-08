"""Maya PBR metallic-roughness material, texture, and sampler builder for glTF 2.0."""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import maya.cmds as cmds

from ..core.loader import decode_data_uri
from ..core.types import GLTFDocument
from ..options import ImportOptions
from .mesh_builder import BuiltPrimitive
from .utils import dag_full_path, sanitize_maya_name

# glTF sampler wrap modes
WRAP_REPEAT = 10497
WRAP_CLAMP_TO_EDGE = 33071
WRAP_MIRRORED_REPEAT = 33648

# glTF sampler filter modes
FILTER_NEAREST = 9728

_MIME_EXTENSIONS = {
    "image/png": ".png",
    "image/jpeg": ".jpg",
    "image/jpg": ".jpg",
    "image/webp": ".webp",
    "image/ktx2": ".ktx2",
    "image/bmp": ".bmp",
}

_SHADER_ATTRS: Dict[str, Dict[str, Any]] = {
    "standardSurface": {
        "base_weight": "base",
        "base_color": "baseColor",
        "metalness": "metalness",
        "roughness": "specularRoughness",
        "ior": "specularIOR",
        "emission_weight": "emission",
        "emission_color": "emissionColor",
        "opacity": "opacity",
        "opacity_is_scalar": False,
        "normal": "normalCamera",
        "coat_weight": "coat",
        "coat_roughness": "coatRoughness",
        "transmission": "transmission",
    },
    "openPBRSurface": {
        "base_weight": "baseWeight",
        "base_color": "baseColor",
        "metalness": "baseMetalness",
        "roughness": "specularRoughness",
        "ior": "specularIOR",
        "emission_weight": "emissionLuminance",
        "emission_color": "emissionColor",
        "opacity": "geometryOpacity",
        "opacity_is_scalar": True,
        "normal": "normalCamera",
        "coat_weight": "coatWeight",
        "coat_roughness": "coatRoughness",
        "transmission": "transmissionWeight",
    },
}


@dataclass
class _TextureHandle:
    file_node: str
    place2d_node: str
    tex_coord: int


class MaterialBuilder:
    """Creates and caches Maya shading networks for glTF 2.0 materials."""

    def __init__(self, doc: GLTFDocument, options: ImportOptions) -> None:
        self.doc = doc
        self.options = options
        self._shader_type = (
            options.shader_type
            if options.shader_type in _SHADER_ATTRS
            else "standardSurface"
        )
        self._attrs = _SHADER_ATTRS[self._shader_type]
        self._image_paths: Dict[int, Optional[str]] = {}
        self._texture_cache: Dict[Tuple[Any, ...], _TextureHandle] = {}
        self._shading_groups: Dict[int, str] = {}
        self._default_sg: Optional[str] = None
        self._textures_dir: Optional[str] = None
        self._uv_links: Dict[int, List[Tuple[str, int]]] = {}  # mat_idx -> [(place2d, texCoord)]

    def build_and_assign(self, primitives: List[BuiltPrimitive]) -> None:
        """Build materials for all primitives and assign shadingGroups to Maya shapes."""
        for bp in primitives:
            if bp.shape_mobj is None:
                continue
            shape_path = dag_full_path(bp.shape_mobj)

            if bp.material_index is None or not self.options.import_materials:
                sg = self._get_default_shading_group()
                cmds.sets(shape_path, edit=True, forceElement=sg)
                continue

            mat_idx = bp.material_index
            if mat_idx < 0 or mat_idx >= len(self.doc.materials):
                sg = self._get_default_shading_group()
                cmds.sets(shape_path, edit=True, forceElement=sg)
                continue

            mat_def = self.doc.materials[mat_idx]
            sg = self._get_or_create_material(mat_idx, mat_def)
            cmds.sets(shape_path, edit=True, forceElement=sg)

            # Set backface culling per glTF 2.0 doubleSided (default False)
            double_sided = bool(mat_def.get("doubleSided", False))
            if cmds.attributeQuery("doubleSided", node=shape_path, exists=True):
                cmds.setAttr(f"{shape_path}.doubleSided", double_sided)

            # Connect secondary UV sets via uvChooser if any texture uses texCoord > 0
            for place2d, tc_idx in self._uv_links.get(mat_idx, []):
                if tc_idx > 0:
                    self._link_uv_set(shape_path, place2d, tc_idx)

    def _get_default_shading_group(self) -> str:
        if self._default_sg is not None:
            return self._default_sg
        shader = cmds.shadingNode(
            self._shader_type, asShader=True, name="glTF_DefaultMaterial"
        )
        cmds.setAttr(f"{shader}.{self._attrs['base_weight']}", 1.0)
        cmds.setAttr(
            f"{shader}.{self._attrs['base_color']}", 1.0, 1.0, 1.0, type="double3"
        )
        cmds.setAttr(f"{shader}.{self._attrs['metalness']}", 0.0)
        cmds.setAttr(f"{shader}.{self._attrs['roughness']}", 1.0)
        sg = cmds.sets(
            renderable=True,
            noSurfaceShader=True,
            empty=True,
            name="glTF_DefaultMaterialSG",
        )
        cmds.connectAttr(f"{shader}.outColor", f"{sg}.surfaceShader", force=True)
        self._default_sg = sg
        return sg

    def _get_or_create_material(self, mat_idx: int, mat_def: Dict[str, Any]) -> str:
        if mat_idx in self._shading_groups:
            return self._shading_groups[mat_idx]

        mat_name = sanitize_maya_name(mat_def.get("name"), f"gltfMaterial_{mat_idx}")
        exts = mat_def.get("extensions", {})
        self._uv_links[mat_idx] = []

        if "KHR_materials_unlit" in exts:
            sg = self._build_unlit_material(mat_idx, mat_name, mat_def)
        else:
            sg = self._build_pbr_material(mat_idx, mat_name, mat_def)

        self._shading_groups[mat_idx] = sg
        return sg

    def _build_unlit_material(
        self, mat_idx: int, mat_name: str, mat_def: Dict[str, Any]
    ) -> str:
        pbr = mat_def.get("pbrMetallicRoughness", {})
        base_factor = pbr.get("baseColorFactor", [1.0, 1.0, 1.0, 1.0])
        shader = cmds.shadingNode("surfaceShader", asShader=True, name=mat_name)

        base_tex = pbr.get("baseColorTexture")
        tex_handle = (
            self._create_texture_node(base_tex, "sRGB", f"{mat_name}_baseColor")
            if base_tex is not None
            else None
        )
        if tex_handle is not None:
            self._uv_links[mat_idx].append((tex_handle.place2d_node, tex_handle.tex_coord))
            self._connect_color_with_factor(
                tex_handle.file_node, base_factor[:3], f"{shader}.outColor", mat_name
            )
            self._connect_alpha_mode(
                mat_def=mat_def,
                base_alpha=float(base_factor[3]),
                file_node=tex_handle.file_node,
                target_attr=f"{shader}.outTransparency",
                invert_for_transparency=True,
                prefix=mat_name,
            )
        else:
            cmds.setAttr(
                f"{shader}.outColor",
                float(base_factor[0]),
                float(base_factor[1]),
                float(base_factor[2]),
                type="double3",
            )
            if mat_def.get("alphaMode", "OPAQUE") == "BLEND":
                trans = 1.0 - float(base_factor[3])
                cmds.setAttr(f"{shader}.outTransparency", trans, trans, trans, type="double3")

        sg = cmds.sets(
            renderable=True, noSurfaceShader=True, empty=True, name=f"{mat_name}SG"
        )
        cmds.connectAttr(f"{shader}.outColor", f"{sg}.surfaceShader", force=True)
        return sg

    def _build_pbr_material(
        self, mat_idx: int, mat_name: str, mat_def: Dict[str, Any]
    ) -> str:
        attrs = self._attrs
        shader = cmds.shadingNode(self._shader_type, asShader=True, name=mat_name)
        pbr = mat_def.get("pbrMetallicRoughness", {})
        exts = mat_def.get("extensions", {})

        # Base color & opacity
        base_factor = pbr.get("baseColorFactor", [1.0, 1.0, 1.0, 1.0])
        cmds.setAttr(f"{shader}.{attrs['base_weight']}", 1.0)

        base_tex = pbr.get("baseColorTexture")
        base_handle = (
            self._create_texture_node(base_tex, "sRGB", f"{mat_name}_baseColor")
            if base_tex is not None
            else None
        )
        if base_handle is not None:
            self._uv_links[mat_idx].append((base_handle.place2d_node, base_handle.tex_coord))

        # Occlusion texture (R channel in Raw space, multiplied onto baseColor)
        occ_tex = mat_def.get("occlusionTexture")
        occ_handle = (
            self._create_texture_node(occ_tex, "Raw", f"{mat_name}_ao")
            if occ_tex is not None
            else None
        )
        if occ_handle is not None:
            self._uv_links[mat_idx].append((occ_handle.place2d_node, occ_handle.tex_coord))

        self._wire_base_color(
            shader=shader,
            base_color_attr=attrs["base_color"],
            base_rgb=base_factor[:3],
            base_handle=base_handle,
            occ_handle=occ_handle,
            occ_strength=float(occ_tex.get("strength", 1.0)) if occ_tex else 1.0,
            prefix=mat_name,
        )

        # Alpha mode (OPAQUE, MASK, BLEND)
        self._connect_alpha_mode(
            mat_def=mat_def,
            base_alpha=float(base_factor[3]),
            file_node=base_handle.file_node if base_handle else None,
            target_attr=f"{shader}.{attrs['opacity']}",
            invert_for_transparency=False,
            scalar_target=bool(attrs["opacity_is_scalar"]),
            prefix=mat_name,
        )

        # Metallic (B channel) & Roughness (G channel)
        metallic_factor = float(pbr.get("metallicFactor", 1.0))
        roughness_factor = float(pbr.get("roughnessFactor", 1.0))
        mr_tex = pbr.get("metallicRoughnessTexture")
        mr_handle = (
            self._create_texture_node(mr_tex, "Raw", f"{mat_name}_metalRough")
            if mr_tex is not None
            else None
        )
        if mr_handle is not None:
            self._uv_links[mat_idx].append((mr_handle.place2d_node, mr_handle.tex_coord))
            self._wire_scalar_channel(
                source_plug=f"{mr_handle.file_node}.outColorB",
                factor=metallic_factor,
                target_attr=f"{shader}.{attrs['metalness']}",
                name=f"{mat_name}_metalMul",
            )
            self._wire_scalar_channel(
                source_plug=f"{mr_handle.file_node}.outColorG",
                factor=roughness_factor,
                target_attr=f"{shader}.{attrs['roughness']}",
                name=f"{mat_name}_roughMul",
            )
        else:
            cmds.setAttr(f"{shader}.{attrs['metalness']}", metallic_factor)
            cmds.setAttr(f"{shader}.{attrs['roughness']}", roughness_factor)

        # Normal map (tangent space)
        norm_tex = mat_def.get("normalTexture")
        if norm_tex is not None:
            norm_handle = self._create_texture_node(norm_tex, "Raw", f"{mat_name}_normal")
            if norm_handle is not None:
                self._uv_links[mat_idx].append((norm_handle.place2d_node, norm_handle.tex_coord))
                bump = cmds.shadingNode("bump2d", asUtility=True, name=f"{mat_name}_bump2d")
                cmds.setAttr(f"{bump}.bumpInterp", 1)  # Tangent space normals
                cmds.setAttr(f"{bump}.bumpDepth", float(norm_tex.get("scale", 1.0)))
                cmds.connectAttr(
                    f"{norm_handle.file_node}.outAlpha", f"{bump}.bumpValue", force=True
                )
                # Note: Maya bump2d tangent-space normal reads outColor when connected to bumpValue
                # Actually in Maya, outColorR -> bumpValue is NOT used for bumpInterp=1; bump2d
                # reads the RGB of the connected texture via outAlpha OR file.outColor -> bumpValue?
                # Wait: bumpValue is a float attribute, Maya VP2 samples the upstream file node's RGB!
                cmds.connectAttr(f"{bump}.outNormal", f"{shader}.{attrs['normal']}", force=True)

        # Emissive
        emissive_factor = list(mat_def.get("emissiveFactor", [0.0, 0.0, 0.0]))
        emissive_strength = float(
            exts.get("KHR_materials_emissive_strength", {}).get("emissiveStrength", 1.0)
        )
        emissive_scaled = [float(c) * emissive_strength for c in emissive_factor]
        emissive_tex = mat_def.get("emissiveTexture")
        emissive_handle = (
            self._create_texture_node(emissive_tex, "sRGB", f"{mat_name}_emissive")
            if emissive_tex is not None
            else None
        )
        if emissive_handle is not None:
            self._uv_links[mat_idx].append(
                (emissive_handle.place2d_node, emissive_handle.tex_coord)
            )
            cmds.setAttr(f"{shader}.{attrs['emission_weight']}", 1.0)
            self._connect_color_with_factor(
                emissive_handle.file_node,
                emissive_scaled,
                f"{shader}.{attrs['emission_color']}",
                f"{mat_name}_emissive",
            )
        elif any(v > 0.0 for v in emissive_scaled):
            cmds.setAttr(f"{shader}.{attrs['emission_weight']}", 1.0)
            cmds.setAttr(
                f"{shader}.{attrs['emission_color']}",
                emissive_scaled[0],
                emissive_scaled[1],
                emissive_scaled[2],
                type="double3",
            )
        else:
            cmds.setAttr(f"{shader}.{attrs['emission_weight']}", 0.0)

        # Optional PBR extensions
        if "KHR_materials_ior" in exts:
            ior = float(exts["KHR_materials_ior"].get("ior", 1.5))
            cmds.setAttr(f"{shader}.{attrs['ior']}", ior)
        else:
            # glTF 2.0 default dielectric F0=0.04 corresponds to IOR 1.5
            cmds.setAttr(f"{shader}.{attrs['ior']}", 1.5)

        if "KHR_materials_clearcoat" in exts:
            cc = exts["KHR_materials_clearcoat"]
            cmds.setAttr(f"{shader}.{attrs['coat_weight']}", float(cc.get("clearcoatFactor", 0.0)))
            cmds.setAttr(
                f"{shader}.{attrs['coat_roughness']}", float(cc.get("clearcoatRoughnessFactor", 0.0))
            )

        if "KHR_materials_transmission" in exts:
            tr = exts["KHR_materials_transmission"]
            cmds.setAttr(
                f"{shader}.{attrs['transmission']}", float(tr.get("transmissionFactor", 0.0))
            )

        sg = cmds.sets(
            renderable=True, noSurfaceShader=True, empty=True, name=f"{mat_name}SG"
        )
        cmds.connectAttr(f"{shader}.outColor", f"{sg}.surfaceShader", force=True)
        return sg

    def _wire_base_color(
        self,
        shader: str,
        base_color_attr: str,
        base_rgb: List[float],
        base_handle: Optional[_TextureHandle],
        occ_handle: Optional[_TextureHandle],
        occ_strength: float,
        prefix: str,
    ) -> None:
        target = f"{shader}.{base_color_attr}"
        if base_handle is None and occ_handle is None:
            cmds.setAttr(
                target,
                float(base_rgb[0]),
                float(base_rgb[1]),
                float(base_rgb[2]),
                type="double3",
            )
            return

        if base_handle is not None and occ_handle is None:
            self._connect_color_with_factor(base_handle.file_node, base_rgb, target, prefix)
            return

        # Combine AO into baseColor: ao_weighted = 1 + strength * (ao - 1)
        assert occ_handle is not None
        ao_plug = self._build_ao_plug(occ_handle.file_node, occ_strength, prefix)
        if base_handle is not None:
            tmp_color_attr = self._connect_color_with_factor(
                base_handle.file_node, base_rgb, None, prefix
            )
            mul = cmds.shadingNode("multiplyDivide", asUtility=True, name=f"{prefix}_aoMul")
            cmds.connectAttr(tmp_color_attr, f"{mul}.input1", force=True)
            for ch in ("X", "Y", "Z"):
                cmds.connectAttr(ao_plug, f"{mul}.input2{ch}", force=True)
            cmds.connectAttr(f"{mul}.output", target, force=True)
        else:
            mul = cmds.shadingNode("multiplyDivide", asUtility=True, name=f"{prefix}_aoMul")
            cmds.setAttr(
                f"{mul}.input1",
                float(base_rgb[0]),
                float(base_rgb[1]),
                float(base_rgb[2]),
                type="double3",
            )
            for ch in ("X", "Y", "Z"):
                cmds.connectAttr(ao_plug, f"{mul}.input2{ch}", force=True)
            cmds.connectAttr(f"{mul}.output", target, force=True)

    def _build_ao_plug(self, file_node: str, strength: float, prefix: str) -> str:
        if abs(strength - 1.0) < 1e-6:
            return f"{file_node}.outColorR"
        blend = cmds.shadingNode("blendColors", asUtility=True, name=f"{prefix}_aoBlend")
        cmds.setAttr(f"{blend}.blender", strength)
        cmds.connectAttr(f"{file_node}.outColorR", f"{blend}.color1R", force=True)
        cmds.setAttr(f"{blend}.color2R", 1.0)
        return f"{blend}.outputR"

    def _connect_color_with_factor(
        self,
        file_node: str,
        rgb: List[float],
        target_attr: Optional[str],
        prefix: str,
    ) -> str:
        if all(abs(float(c) - 1.0) < 1e-6 for c in rgb):
            out_plug = f"{file_node}.outColor"
        else:
            mul = cmds.shadingNode("multiplyDivide", asUtility=True, name=f"{prefix}_colorMul")
            cmds.connectAttr(f"{file_node}.outColor", f"{mul}.input1", force=True)
            cmds.setAttr(
                f"{mul}.input2", float(rgb[0]), float(rgb[1]), float(rgb[2]), type="double3"
            )
            out_plug = f"{mul}.output"

        if target_attr is not None:
            cmds.connectAttr(out_plug, target_attr, force=True)
        return out_plug

    def _wire_scalar_channel(
        self, source_plug: str, factor: float, target_attr: str, name: str
    ) -> None:
        if abs(factor - 1.0) < 1e-6:
            cmds.connectAttr(source_plug, target_attr, force=True)
            return
        mul = cmds.shadingNode("multiplyDivide", asUtility=True, name=name)
        cmds.connectAttr(source_plug, f"{mul}.input1X", force=True)
        cmds.setAttr(f"{mul}.input2X", factor)
        cmds.connectAttr(f"{mul}.outputX", target_attr, force=True)

    def _connect_alpha_mode(
        self,
        mat_def: Dict[str, Any],
        base_alpha: float,
        file_node: Optional[str],
        target_attr: str,
        invert_for_transparency: bool,
        prefix: str,
        scalar_target: bool = False,
    ) -> None:
        alpha_mode = mat_def.get("alphaMode", "OPAQUE")
        if alpha_mode == "OPAQUE":
            val = 0.0 if invert_for_transparency else 1.0
            if scalar_target:
                cmds.setAttr(target_attr, val)
            else:
                cmds.setAttr(target_attr, val, val, val, type="double3")
            return

        if file_node is None:
            alpha_val = base_alpha
            if alpha_mode == "MASK":
                cutoff = float(mat_def.get("alphaCutoff", 0.5))
                alpha_val = 1.0 if base_alpha >= cutoff else 0.0
            val = (1.0 - alpha_val) if invert_for_transparency else alpha_val
            if scalar_target:
                cmds.setAttr(target_attr, val)
            else:
                cmds.setAttr(target_attr, val, val, val, type="double3")
            return

        # Combine file.outAlpha * base_alpha
        if abs(base_alpha - 1.0) < 1e-6:
            alpha_plug = f"{file_node}.outAlpha"
        else:
            mul = cmds.shadingNode("multiplyDivide", asUtility=True, name=f"{prefix}_alphaMul")
            cmds.connectAttr(f"{file_node}.outAlpha", f"{mul}.input1X", force=True)
            cmds.setAttr(f"{mul}.input2X", base_alpha)
            alpha_plug = f"{mul}.outputX"

        if alpha_mode == "MASK":
            cutoff = float(mat_def.get("alphaCutoff", 0.5))
            cond = cmds.shadingNode("condition", asUtility=True, name=f"{prefix}_alphaMask")
            cmds.setAttr(f"{cond}.operation", 3)  # Greater or Equal
            cmds.connectAttr(alpha_plug, f"{cond}.firstTerm", force=True)
            cmds.setAttr(f"{cond}.secondTerm", cutoff)
            pass_val = 0.0 if invert_for_transparency else 1.0
            fail_val = 1.0 if invert_for_transparency else 0.0
            cmds.setAttr(f"{cond}.colorIfTrue", pass_val, pass_val, pass_val, type="double3")
            cmds.setAttr(f"{cond}.colorIfFalse", fail_val, fail_val, fail_val, type="double3")
            if scalar_target:
                cmds.connectAttr(f"{cond}.outColorR", target_attr, force=True)
            else:
                cmds.connectAttr(f"{cond}.outColor", target_attr, force=True)
            return

        # BLEND
        if invert_for_transparency:
            rev = cmds.shadingNode("reverse", asUtility=True, name=f"{prefix}_alphaRev")
            for ch in ("X", "Y", "Z"):
                cmds.connectAttr(alpha_plug, f"{rev}.input{ch}", force=True)
            if scalar_target:
                cmds.connectAttr(f"{rev}.outputX", target_attr, force=True)
            else:
                cmds.connectAttr(f"{rev}.output", target_attr, force=True)
        else:
            if scalar_target:
                cmds.connectAttr(alpha_plug, target_attr, force=True)
            else:
                for ch in ("R", "G", "B"):
                    cmds.connectAttr(alpha_plug, f"{target_attr}{ch}", force=True)

    def _create_texture_node(
        self,
        tex_info: Dict[str, Any],
        color_space: str,
        name_prefix: str,
    ) -> Optional[_TextureHandle]:
        tex_idx = int(tex_info["index"])
        if tex_idx < 0 or tex_idx >= len(self.doc.textures):
            return None

        tex_def = self.doc.textures[tex_idx]
        if "source" not in tex_def:
            return None

        img_idx = int(tex_def["source"])
        img_path = self._resolve_image_path(img_idx)
        if img_path is None:
            return None

        sampler_idx = tex_def.get("sampler")
        tex_coord = int(tex_info.get("texCoord", 0))
        transform = tex_info.get("extensions", {}).get("KHR_texture_transform")
        if transform and "texCoord" in transform:
            tex_coord = int(transform["texCoord"])

        transform_key = None
        if transform:
            transform_key = (
                tuple(transform.get("offset", (0.0, 0.0))),
                float(transform.get("rotation", 0.0)),
                tuple(transform.get("scale", (1.0, 1.0))),
            )

        cache_key = (img_idx, sampler_idx, color_space, tex_coord, transform_key)
        if cache_key in self._texture_cache:
            return self._texture_cache[cache_key]

        file_node = cmds.shadingNode("file", asTexture=True, isColorManaged=True, name=name_prefix)
        place2d = cmds.shadingNode("place2dTexture", asUtility=True, name=f"{name_prefix}_p2d")

        for src_attr, dst_attr in (
            ("coverage", "coverage"),
            ("translateFrame", "translateFrame"),
            ("rotateFrame", "rotateFrame"),
            ("mirrorU", "mirrorU"),
            ("mirrorV", "mirrorV"),
            ("stagger", "stagger"),
            ("wrapU", "wrapU"),
            ("wrapV", "wrapV"),
            ("repeatUV", "repeatUV"),
            ("offset", "offset"),
            ("rotateUV", "rotateUV"),
            ("noiseUV", "noiseUV"),
            ("vertexUvOne", "vertexUvOne"),
            ("vertexUvTwo", "vertexUvTwo"),
            ("vertexUvThree", "vertexUvThree"),
            ("vertexCameraOne", "vertexCameraOne"),
            ("outUV", "uvCoord"),
            ("outUvFilterSize", "uvFilterSize"),
        ):
            cmds.connectAttr(f"{place2d}.{src_attr}", f"{file_node}.{dst_attr}", force=True)

        cmds.setAttr(f"{file_node}.fileTextureName", img_path, type="string")
        cmds.setAttr(f"{file_node}.colorSpace", color_space, type="string")
        if color_space == "Raw":
            cmds.setAttr(f"{file_node}.ignoreColorSpaceFileRules", True)

        # Apply glTF sampler settings
        sampler = (
            self.doc.samplers[int(sampler_idx)]
            if sampler_idx is not None and 0 <= int(sampler_idx) < len(self.doc.samplers)
            else {}
        )
        self._apply_wrap_mode(place2d, "U", int(sampler.get("wrapS", WRAP_REPEAT)))
        self._apply_wrap_mode(place2d, "V", int(sampler.get("wrapT", WRAP_REPEAT)))
        if sampler.get("magFilter") == FILTER_NEAREST or sampler.get("minFilter") == FILTER_NEAREST:
            cmds.setAttr(f"{file_node}.filterType", 0)

        # Apply KHR_texture_transform
        if transform:
            sx, sy = (float(v) for v in transform.get("scale", [1.0, 1.0]))
            ox, oy = (float(v) for v in transform.get("offset", [0.0, 0.0]))
            rot = float(transform.get("rotation", 0.0))
            cmds.setAttr(f"{place2d}.repeatU", sx)
            cmds.setAttr(f"{place2d}.repeatV", sy)
            cmds.setAttr(f"{place2d}.offsetU", ox)
            cmds.setAttr(f"{place2d}.offsetV", 1.0 - sy - oy)
            if abs(rot) > 1e-8:
                cmds.setAttr(f"{place2d}.rotateUV", -math.degrees(rot))

        handle = _TextureHandle(file_node=file_node, place2d_node=place2d, tex_coord=tex_coord)
        self._texture_cache[cache_key] = handle
        return handle

    @staticmethod
    def _apply_wrap_mode(place2d: str, axis: str, wrap_mode: int) -> None:
        if wrap_mode == WRAP_CLAMP_TO_EDGE:
            cmds.setAttr(f"{place2d}.wrap{axis}", False)
            cmds.setAttr(f"{place2d}.mirror{axis}", False)
        elif wrap_mode == WRAP_MIRRORED_REPEAT:
            cmds.setAttr(f"{place2d}.wrap{axis}", True)
            cmds.setAttr(f"{place2d}.mirror{axis}", True)
        else:
            cmds.setAttr(f"{place2d}.wrap{axis}", True)
            cmds.setAttr(f"{place2d}.mirror{axis}", False)

    def _link_uv_set(self, shape_path: str, place2d: str, tc_idx: int) -> None:
        uv_set_name = f"TEXCOORD_{tc_idx}"
        uv_sets = cmds.polyUVSet(shape_path, query=True, allUVSets=True) or []
        if uv_set_name not in uv_sets:
            return
        set_slot = uv_sets.index(uv_set_name)
        chooser = cmds.shadingNode("uvChooser", asUtility=True, name=f"{place2d}_uvChooser")
        cmds.connectAttr(
            f"{shape_path}.uvSet[{set_slot}].uvSetName",
            f"{chooser}.uvSets[0]",
            force=True,
        )
        cmds.connectAttr(f"{chooser}.outUv", f"{place2d}.uvCoord", force=True)

    def _resolve_image_path(self, img_idx: int) -> Optional[str]:
        if img_idx in self._image_paths:
            return self._image_paths[img_idx]
        if img_idx < 0 or img_idx >= len(self.doc.images):
            self._image_paths[img_idx] = None
            return None

        img_def = self.doc.images[img_idx]
        uri = img_def.get("uri")
        mime_type = img_def.get("mimeType")

        if uri is not None and not uri.startswith("data:"):
            rel_path = uri[7:] if uri.lower().startswith("file://") else uri
            from urllib.parse import unquote

            candidate = os.path.normpath(os.path.join(self.doc.base_dir, unquote(rel_path)))
            if os.path.isfile(candidate):
                self._image_paths[img_idx] = candidate
                return candidate
            self.doc.warnings.append(f"Image {img_idx} file not found: {candidate}")
            self._image_paths[img_idx] = None
            return None

        # Embedded image (data URI or bufferView) -> write to textures directory
        img_bytes: Optional[bytes] = None
        if uri is not None and uri.startswith("data:"):
            img_bytes, data_mime = decode_data_uri(uri)
            mime_type = mime_type or data_mime
        elif "bufferView" in img_def:
            bv = self.doc.buffer_views[int(img_def["bufferView"])]
            buf = self.doc.buffers[int(bv["buffer"])]
            offset = int(bv.get("byteOffset", 0))
            length = int(bv["byteLength"])
            img_bytes = buf[offset : offset + length]

        if not img_bytes:
            self._image_paths[img_idx] = None
            return None

        tex_dir = self._ensure_textures_dir()
        ext = _detect_image_extension(img_bytes, mime_type)
        base_name = sanitize_maya_name(img_def.get("name"), f"image_{img_idx}")[:64]
        out_path = os.path.join(tex_dir, f"{base_name}_{img_idx}{ext}")
        with open(out_path, "wb") as f:
            f.write(img_bytes)

        self._image_paths[img_idx] = out_path
        return out_path

    def _ensure_textures_dir(self) -> str:
        if self._textures_dir is not None:
            os.makedirs(self._textures_dir, exist_ok=True)
            return self._textures_dir
        if self.options.textures_dir:
            self._textures_dir = os.path.abspath(self.options.textures_dir)
        else:
            stem = os.path.splitext(os.path.basename(self.doc.source_path))[0]
            self._textures_dir = os.path.join(self.doc.base_dir, f"{stem}_textures")
        os.makedirs(self._textures_dir, exist_ok=True)
        return self._textures_dir


def _detect_image_extension(data: bytes, mime_type: Optional[str]) -> str:
    if mime_type and mime_type.lower() in _MIME_EXTENSIONS:
        return _MIME_EXTENSIONS[mime_type.lower()]
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return ".png"
    if data.startswith(b"\xff\xd8\xff"):
        return ".jpg"
    if data.startswith(b"RIFF") and data[8:12] == b"WEBP":
        return ".webp"
    if data.startswith(b"\xabKTX 20"):
        return ".ktx2"
    return ".png"
