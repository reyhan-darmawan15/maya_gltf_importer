# Maya glTF 2.0 Importer (`maya_gltf_importer`)

Autodesk Maya 2026 Python plugin for importing **glTF 2.0** (`.gltf` and `.glb`) files following the Khronos glTF 2.0 Specification.

## Features
- **Formats**: Binary `.glb` (header + JSON/BIN chunks, unknown chunk resilience) and `.gltf` (external `.bin`, `data:` base64 URIs, relative images).
- **Direct Maya Import Integration**: Registered `MPxFileTranslator` (`glTF 2.0 ( *.glb *.gltf )`) in `File -> Import...` with a full options UI (`gltfTranslatorOpts`) and `cmds.gltfImport` scripting command.
- **Coordinate System & Fidelity**: Default Y-up (`+Y` up, `+Z` forward, right-handed) and default `1.0` scale so 3D data is imported as-is, with only the exact structural/coordinate adjustments required for Maya compatibility (`V -> 1 - V` UV flip, column-major to row-major matrix conversion, `segmentScaleCompensate=False` on joints, `bindPreMatrix` on `skinCluster`).
- **Geometry & Deformers**: `TRIANGLES`, `TRIANGLE_STRIP`, `TRIANGLE_FAN`, `LINES`/`LINE_STRIP`/`LINE_LOOP`, `POINTS`, locked vertex normals, multiple UV sets (`TEXCOORD_0..n`), vertex color sets (`COLOR_0..n`), and morph targets (`blendShape`).
- **Skinning & Animations**: `skinCluster` with multi-set joint/weight accessors (`JOINTS_0..n`, `WEIGHTS_0..n`) and `inverseBindMatrices`; `STEP`, `LINEAR`, and `CUBICSPLINE` animations on `translation`, `rotation`, `scale`, and morph `weights`.
- **PBR Materials & Scene Extras**: `standardSurface` or `openPBRSurface` shaders, `KHR_materials_unlit`, `KHR_materials_emissive_strength`, `KHR_materials_ior`, `KHR_materials_clearcoat`, `KHR_materials_transmission`, `KHR_texture_transform`, `perspective`/`orthographic` cameras, and `KHR_lights_punctual`.

## Deployment (Maya 2026)
Run from PowerShell:
```powershell
.\deploy.ps1
```
This installs the Maya module to `%USERPROFILE%\Documents\maya\modules\maya_gltf_importer` and enables auto-load for `gltf_importer_plugin.py` in Maya 2026.

## Running Tests
```powershell
& "C:\Program Files\Autodesk\Maya2026\bin\mayapy.exe" -m unittest discover -s tests -v
```
