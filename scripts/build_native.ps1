$ErrorActionPreference = "Stop"

$projectRoot = Split-Path -Parent $PSScriptRoot
$cppRoot = Join-Path $projectRoot "cpp"
$buildDir = Join-Path $projectRoot "build\native"
$nativeDll = Join-Path $projectRoot "native\neon_photometry_core.dll"
$vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
$visualStudio = $null
if (Test-Path $vswhere) {
    $visualStudio = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
}

if (-not $visualStudio) {
    # VS Code is an editor, not a compiler; the C++ build needs the MSVC toolchain.
    throw ("Visual Studio C++ Build Tools were not found (VS Code alone is not enough). Install them with:`n" +
           "  winget install --id Microsoft.VisualStudio.2022.BuildTools --override `"--passive --wait --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended`"`n" +
           "then open a new terminal and run this script again.")
}

$cmake = Get-Command cmake -ErrorAction SilentlyContinue
if ($cmake) {
    $cmakeExe = $cmake.Source
} elseif ($visualStudio) {
    $bundledCmake = Join-Path $visualStudio "Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe"
    if (Test-Path $bundledCmake) {
        $cmakeExe = $bundledCmake
    }
}

if ($cmakeExe) {
    & $cmakeExe -S $cppRoot -B $buildDir -G "Visual Studio 17 2022" -A x64
    if ($LASTEXITCODE -ne 0) {
        throw "Native CMake configuration failed."
    }

    & $cmakeExe --build $buildDir --config Release
    if ($LASTEXITCODE -ne 0) {
        throw "Native C++ build failed."
    }
} elseif ($visualStudio) {
    $vcvars = Join-Path $visualStudio "VC\Auxiliary\Build\vcvars64.bat"
    $source = Join-Path $cppRoot "src\photometry_core.cpp"
    $sdkInclude = "${env:ProgramFiles(x86)}\Windows Kits\10\Include"
    if (-not (Test-Path $sdkInclude) -or -not (Get-ChildItem $sdkInclude -Directory -ErrorAction SilentlyContinue)) {
        throw "Visual Studio C++ Build Tools are installed without a Windows SDK. Add a Windows 10 or Windows 11 SDK component, then run this script again."
    }
    New-Item -ItemType Directory -Force -Path $buildDir, (Split-Path -Parent $nativeDll) | Out-Null
    $importLibrary = Join-Path $buildDir "photometry_core.lib"
    $compile = "call `"$vcvars`" >nul && cl.exe /nologo /O2 /std:c++17 /EHsc /W4 /LD `"$source`" /Fo`"$buildDir\photometry_core.obj`" /link /OUT:`"$nativeDll`" /IMPLIB:`"$importLibrary`""
    & cmd.exe /d /c $compile
    if ($LASTEXITCODE -ne 0) {
        throw "Native C++ build failed."
    }
} else {
    throw "CMake and Visual Studio C++ Build Tools were not found."
}

if (-not (Test-Path $nativeDll)) {
    throw "Native build completed without producing $nativeDll"
}

Write-Host "Native accelerator ready: $nativeDll"
