<#
.SYNOPSIS
    Deploys the Maya glTF 2.0 Importer plugin to the user's Maya modules directory
    and enables auto-load for Maya 2026.
#>
[CmdletBinding()]
param(
    [string]$MayaVersion = "2026",
    [switch]$NoAutoLoad
)

$ErrorActionPreference = "Stop"

$RepoRoot = $PSScriptRoot
$MayaUserDir = Join-Path $env:USERPROFILE "Documents\maya"
$ModulesDir = Join-Path $MayaUserDir "modules"
$TargetModuleDir = Join-Path $ModulesDir "maya_gltf_importer"
$TargetModFile = Join-Path $ModulesDir "maya_gltf_importer.mod"

New-Item -ItemType Directory -Force -Path $ModulesDir | Out-Null

if (Test-Path $TargetModuleDir) {
    Remove-Item -Recurse -Force $TargetModuleDir
}
New-Item -ItemType Directory -Force -Path $TargetModuleDir | Out-Null

Copy-Item -Recurse -Force (Join-Path $RepoRoot "plug-ins") (Join-Path $TargetModuleDir "plug-ins")
Copy-Item -Recurse -Force (Join-Path $RepoRoot "scripts") (Join-Path $TargetModuleDir "scripts")
Copy-Item -Force (Join-Path $RepoRoot "maya_gltf_importer.mod") (Join-Path $TargetModuleDir "maya_gltf_importer.mod")

$ModulePathForward = ($TargetModuleDir -replace "\\", "/")
$ModContent = @(
    "+ maya_gltf_importer 1.0.0 $ModulePathForward"
    "scripts: scripts"
    "plug-ins: plug-ins"
) -join "`r`n"
$Utf8NoBom = New-Object System.Text.UTF8Encoding $false
[System.IO.File]::WriteAllText($TargetModFile, "$ModContent`r`n", $Utf8NoBom)

Write-Host "Deployed Maya module to: $TargetModuleDir"
Write-Host "Wrote module descriptor: $TargetModFile"

if (-not $NoAutoLoad) {
    $PrefsDir = Join-Path $MayaUserDir "$MayaVersion\prefs"
    $PluginPrefs = Join-Path $PrefsDir "pluginPrefs.mel"
    $AutoLoadLine = 'evalDeferred("autoLoadPlugin(\"\", \"gltf_importer_plugin.py\", \"gltf_importer_plugin\")");'

    if (Test-Path $PluginPrefs) {
        $existing = Get-Content -Path $PluginPrefs -Raw
        if ($existing -notmatch "gltf_importer_plugin\.py") {
            Add-Content -Path $PluginPrefs -Value "`r`n$AutoLoadLine" -Encoding UTF8
            Write-Host "Enabled auto-load in: $PluginPrefs"
        } else {
            Write-Host "Auto-load already configured in: $PluginPrefs"
        }
    } else {
        New-Item -ItemType Directory -Force -Path $PrefsDir | Out-Null
        @(
            "//Maya Preference $MayaVersion"
            "//"
            $AutoLoadLine
        ) | Set-Content -Path $PluginPrefs -Encoding UTF8
        Write-Host "Created pluginPrefs with auto-load: $PluginPrefs"
    }
}
