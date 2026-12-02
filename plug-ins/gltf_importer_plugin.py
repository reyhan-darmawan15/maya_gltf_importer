"""Autodesk Maya 2026 Plugin Entry Point for glTF 2.0 (.gltf / .glb) Importer."""

from __future__ import annotations

import os
import sys

import maya.mel as mel
import maya.OpenMaya as om1
import maya.OpenMayaMPx as ompx

# Ensure the module's scripts directory is on sys.path
_PLUGIN_FILE = globals().get("__file__", None)
if _PLUGIN_FILE:
    _PLUGIN_DIR = os.path.dirname(os.path.abspath(_PLUGIN_FILE))
    _SCRIPTS_DIR = os.path.abspath(os.path.join(_PLUGIN_DIR, "..", "scripts"))
    if os.path.isdir(_SCRIPTS_DIR) and _SCRIPTS_DIR not in sys.path:
        sys.path.insert(0, _SCRIPTS_DIR)

from gltf_maya import ImportOptions, __version__, import_gltf  # noqa: E402

TRANSLATOR_NAME = "glTF 2.0"
COMMAND_NAME = "gltfImport"
OPTIONS_SCRIPT_NAME = "gltfTranslatorOpts"
DEFAULT_OPTIONS_STRING = (
    "scale=1.0;convertUnits=0;upAxis=y;materials=1;shaderType=standardSurface;"
    "skeleton=1;skinning=1;blendshapes=1;animations=1;cameras=1;lights=1;groupRoot=0"
)

_OPTIONS_MEL = r'''
global proc int gltfTranslatorOpts(string $parent, string $action, string $initialSettings, string $resultCallback)
{
    int $bResult = 1;

    if ($action == "post") {
        setParent $parent;
        columnLayout -adjustableColumn true -rowSpacing 6 gltfOptsLayout;

        float $scale = 1.0;
        int $convertUnits = 0;
        string $upAxis = "y";
        int $materials = 1;
        string $shaderType = "standardSurface";
        int $skeleton = 1;
        int $skinning = 1;
        int $blendshapes = 1;
        int $animations = 1;
        int $cameras = 1;
        int $lights = 1;
        int $groupRoot = 0;

        string $opts[];
        tokenize($initialSettings, ";", $opts);
        for ($opt in $opts) {
            string $kv[];
            tokenize($opt, "=", $kv);
            if (size($kv) < 2) continue;
            string $k = $kv[0];
            string $v = $kv[1];
            if ($k == "scale") $scale = float($v);
            else if ($k == "convertUnits") $convertUnits = int($v);
            else if ($k == "upAxis") $upAxis = $v;
            else if ($k == "materials") $materials = int($v);
            else if ($k == "shaderType") $shaderType = $v;
            else if ($k == "skeleton") $skeleton = int($v);
            else if ($k == "skinning") $skinning = int($v);
            else if ($k == "blendshapes") $blendshapes = int($v);
            else if ($k == "animations") $animations = int($v);
            else if ($k == "cameras") $cameras = int($v);
            else if ($k == "lights") $lights = int($v);
            else if ($k == "groupRoot") $groupRoot = int($v);
        }

        frameLayout -label "glTF 2.0 Import Options" -collapsable false -marginWidth 8 -marginHeight 6;
        columnLayout -adjustableColumn true -rowSpacing 4;

            floatFieldGrp -label "Scale Factor" -precision 4 -value1 $scale gltfOptScale;
            checkBoxGrp -numberOfCheckBoxes 1 -label1 "Convert Meters to Scene Units" -value1 $convertUnits gltfOptConvertUnits;

            optionMenuGrp -label "Up Axis" gltfOptUpAxis;
                menuItem -label "Y-Up (Maya Default)";
                menuItem -label "Z-Up";
            if ($upAxis == "z") {
                optionMenuGrp -e -select 2 gltfOptUpAxis;
            } else {
                optionMenuGrp -e -select 1 gltfOptUpAxis;
            }

            separator -style "in" -height 8;

            checkBoxGrp -numberOfCheckBoxes 1 -label1 "Import Materials & Textures" -value1 $materials gltfOptMaterials;
            optionMenuGrp -label "Shader Type" gltfOptShaderType;
                menuItem -label "standardSurface";
                menuItem -label "openPBRSurface";
            if ($shaderType == "openPBRSurface") {
                optionMenuGrp -e -select 2 gltfOptShaderType;
            } else {
                optionMenuGrp -e -select 1 gltfOptShaderType;
            }

            separator -style "in" -height 8;

            checkBoxGrp -numberOfCheckBoxes 1 -label1 "Import Skeleton Joints" -value1 $skeleton gltfOptSkeleton;
            checkBoxGrp -numberOfCheckBoxes 1 -label1 "Import Skinning" -value1 $skinning gltfOptSkinning;
            checkBoxGrp -numberOfCheckBoxes 1 -label1 "Import BlendShapes (Morph Targets)" -value1 $blendshapes gltfOptBlendshapes;
            checkBoxGrp -numberOfCheckBoxes 1 -label1 "Import Animations" -value1 $animations gltfOptAnimations;
            checkBoxGrp -numberOfCheckBoxes 1 -label1 "Import Cameras" -value1 $cameras gltfOptCameras;
            checkBoxGrp -numberOfCheckBoxes 1 -label1 "Import Lights (KHR_lights_punctual)" -value1 $lights gltfOptLights;
            checkBoxGrp -numberOfCheckBoxes 1 -label1 "Group Scene Under Root Transform" -value1 $groupRoot gltfOptGroupRoot;

        setParent ..;
        setParent ..;
    }
    else if ($action == "query") {
        float $scale = `floatFieldGrp -q -value1 gltfOptScale`;
        int $convertUnits = `checkBoxGrp -q -value1 gltfOptConvertUnits`;
        int $upSel = `optionMenuGrp -q -select gltfOptUpAxis`;
        string $upAxis = ($upSel == 2) ? "z" : "y";
        int $materials = `checkBoxGrp -q -value1 gltfOptMaterials`;
        int $shSel = `optionMenuGrp -q -select gltfOptShaderType`;
        string $shaderType = ($shSel == 2) ? "openPBRSurface" : "standardSurface";
        int $skeleton = `checkBoxGrp -q -value1 gltfOptSkeleton`;
        int $skinning = `checkBoxGrp -q -value1 gltfOptSkinning`;
        int $blendshapes = `checkBoxGrp -q -value1 gltfOptBlendshapes`;
        int $animations = `checkBoxGrp -q -value1 gltfOptAnimations`;
        int $cameras = `checkBoxGrp -q -value1 gltfOptCameras`;
        int $lights = `checkBoxGrp -q -value1 gltfOptLights`;
        int $groupRoot = `checkBoxGrp -q -value1 gltfOptGroupRoot`;

        string $result = (
            "scale=" + $scale +
            ";convertUnits=" + $convertUnits +
            ";upAxis=" + $upAxis +
            ";materials=" + $materials +
            ";shaderType=" + $shaderType +
            ";skeleton=" + $skeleton +
            ";skinning=" + $skinning +
            ";blendshapes=" + $blendshapes +
            ";animations=" + $animations +
            ";cameras=" + $cameras +
            ";lights=" + $lights +
            ";groupRoot=" + $groupRoot
        );
        eval($resultCallback + " \"" + $result + "\"");
    }
    else if ($action == "fileselected") {
        $bResult = 1;
    }
    else {
        $bResult = 0;
    }

    return $bResult;
}
'''


class GLTFFileTranslator(ompx.MPxFileTranslator):
    """Maya MPxFileTranslator integrating glTF 2.0 (.gltf / .glb) with File -> Import."""

    def __init__(self) -> None:
        super().__init__()

    def haveReadMethod(self) -> bool:
        return True

    def haveWriteMethod(self) -> bool:
        return False

    def canBeOpened(self) -> bool:
        return True

    def defaultExtension(self) -> str:
        return "glb"

    def filter(self) -> str:
        return "*.glb;*.gltf"

    def identifyFile(self, file_object, buffer, size):
        name = file_object.name().lower()
        if name.endswith(".glb") or name.endswith(".gltf"):
            return ompx.MPxFileTranslator.kIsMyFileType

        if size >= 4:
            try:
                if isinstance(buffer, bytes) and buffer.startswith(b"glTF"):
                    return ompx.MPxFileTranslator.kIsMyFileType
                if isinstance(buffer, str) and buffer.startswith("glTF"):
                    return ompx.MPxFileTranslator.kIsMyFileType
            except Exception:
                pass

        return ompx.MPxFileTranslator.kNotMyFileType

    def reader(self, file_object, option_string, access_mode):
        file_path = file_object.resolvedFullName()
        if not file_path or not os.path.exists(file_path):
            file_path = file_object.fullName()

        options = ImportOptions.from_option_string(option_string)
        try:
            import_gltf(file_path=file_path, options=options)
        except Exception as exc:
            om1.MGlobal.displayError(f"[gltf_maya] Failed to import '{file_path}': {exc}")
            raise


def translator_creator():
    return ompx.asMPxPtr(GLTFFileTranslator())


class GLTFImportCommand(ompx.MPxCommand):
    """Maya MEL/Python command: gltfImport -file 'model.glb' [-scale 1.0] [-shaderType 'standardSurface']."""

    def __init__(self) -> None:
        super().__init__()

    @staticmethod
    def syntax_creator():
        syntax = om1.MSyntax()
        syntax.addFlag("-f", "-file", om1.MSyntax.kString)
        syntax.addFlag("-s", "-scale", om1.MSyntax.kDouble)
        syntax.addFlag("-cu", "-convertUnits", om1.MSyntax.kBoolean)
        syntax.addFlag("-ua", "-upAxis", om1.MSyntax.kString)
        syntax.addFlag("-m", "-materials", om1.MSyntax.kBoolean)
        syntax.addFlag("-st", "-shaderType", om1.MSyntax.kString)
        syntax.addFlag("-sk", "-skeleton", om1.MSyntax.kBoolean)
        syntax.addFlag("-skn", "-skinning", om1.MSyntax.kBoolean)
        syntax.addFlag("-bs", "-blendshapes", om1.MSyntax.kBoolean)
        syntax.addFlag("-an", "-animations", om1.MSyntax.kBoolean)
        syntax.addFlag("-cam", "-cameras", om1.MSyntax.kBoolean)
        syntax.addFlag("-lt", "-lights", om1.MSyntax.kBoolean)
        syntax.addFlag("-gr", "-groupRoot", om1.MSyntax.kBoolean)
        return syntax

    def doIt(self, args) -> None:
        arg_db = om1.MArgDatabase(self.syntax(), args)
        if not arg_db.isFlagSet("-file"):
            om1.MGlobal.displayError("[gltf_maya] -file flag is required.")
            return

        file_path = arg_db.flagArgumentString("-file", 0)
        opts = ImportOptions()
        if arg_db.isFlagSet("-scale"):
            opts.scale_factor = arg_db.flagArgumentDouble("-scale", 0)
        if arg_db.isFlagSet("-convertUnits"):
            opts.convert_units = arg_db.flagArgumentBool("-convertUnits", 0)
        if arg_db.isFlagSet("-upAxis"):
            val = arg_db.flagArgumentString("-upAxis", 0).lower()
            if val in ("y", "z"):
                opts.up_axis = val
        if arg_db.isFlagSet("-materials"):
            opts.import_materials = arg_db.flagArgumentBool("-materials", 0)
        if arg_db.isFlagSet("-shaderType"):
            opts.shader_type = arg_db.flagArgumentString("-shaderType", 0)
        if arg_db.isFlagSet("-skeleton"):
            opts.import_skeleton = arg_db.flagArgumentBool("-skeleton", 0)
        if arg_db.isFlagSet("-skinning"):
            opts.import_skinning = arg_db.flagArgumentBool("-skinning", 0)
        if arg_db.isFlagSet("-blendshapes"):
            opts.import_blendshapes = arg_db.flagArgumentBool("-blendshapes", 0)
        if arg_db.isFlagSet("-animations"):
            opts.import_animations = arg_db.flagArgumentBool("-animations", 0)
        if arg_db.isFlagSet("-cameras"):
            opts.import_cameras = arg_db.flagArgumentBool("-cameras", 0)
        if arg_db.isFlagSet("-lights"):
            opts.import_lights = arg_db.flagArgumentBool("-lights", 0)
        if arg_db.isFlagSet("-groupRoot"):
            opts.group_root = arg_db.flagArgumentBool("-groupRoot", 0)

        import_gltf(file_path=file_path, options=opts)


def command_creator():
    return ompx.asMPxPtr(GLTFImportCommand())


def initializePlugin(plugin_mobj) -> None:
    """Register glTF 2.0 file translator, MEL options UI, and gltfImport command."""
    fn_plugin = ompx.MFnPlugin(plugin_mobj, "maya_gltf_importer", __version__, "Any")

    mel.eval(_OPTIONS_MEL)

    fn_plugin.registerFileTranslator(
        TRANSLATOR_NAME,
        "",
        translator_creator,
        OPTIONS_SCRIPT_NAME,
        DEFAULT_OPTIONS_STRING,
        False,
    )
    fn_plugin.registerCommand(
        COMMAND_NAME,
        command_creator,
        GLTFImportCommand.syntax_creator,
    )


def uninitializePlugin(plugin_mobj) -> None:
    """Deregister glTF 2.0 file translator and gltfImport command."""
    fn_plugin = ompx.MFnPlugin(plugin_mobj)
    fn_plugin.deregisterCommand(COMMAND_NAME)
    fn_plugin.deregisterFileTranslator(TRANSLATOR_NAME)
