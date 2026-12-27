param(
    [string]$BuildType = "Release",
    [switch]$Clean
)

$ErrorActionPreference = "Stop"

$vsPath = & "C:\Program Files (x86)\Microsoft Visual Studio\Installer\vswhere.exe" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if (-not $vsPath) {
    throw "Visual Studio with C++ x64 tools not found."
}

$vcvars = Join-Path $vsPath "VC\Auxiliary\Build\vcvars64.bat"
$cmakeBin = Join-Path $vsPath "Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe"
$ninjaBin = Join-Path $vsPath "Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja\ninja.exe"

if (-not (Test-Path $cmakeBin)) { throw "CMake not found at $cmakeBin" }
if (-not (Test-Path $ninjaBin)) { throw "Ninja not found at $ninjaBin" }

$buildDir = Join-Path $PSScriptRoot "..\build"
if ($Clean -and (Test-Path $buildDir)) {
    Remove-Item -Recurse -Force $buildDir
}

# Import MSVC x64 environment into current PowerShell session
$envDump = cmd.exe /c "`"$vcvars`" >nul && set"
foreach ($line in $envDump) {
    if ($line -match '^([^=]+)=(.*)$') {
        [System.Environment]::SetEnvironmentVariable($matches[1], $matches[2], 'Process')
    }
}

# Prefer CUDA 12.9 explicitly
$cuda129 = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9"
if (Test-Path $cuda129) {
    $env:CUDA_PATH = $cuda129
    $env:PATH = "$cuda129\bin;$env:PATH"
}

Write-Host "[fermi] Configuring ($BuildType, SM 8.9 + Zen 4 AVX-512)..." -ForegroundColor Cyan
& $cmakeBin -S (Join-Path $PSScriptRoot "..") -B $buildDir -G Ninja `
    "-DCMAKE_MAKE_PROGRAM=$ninjaBin" `
    "-DCMAKE_BUILD_TYPE=$BuildType" `
    "-DCMAKE_CUDA_ARCHITECTURES=89"

if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "[fermi] Building all Fermi targets (phase1..4 + fermi_server)..." -ForegroundColor Cyan
& $cmakeBin --build $buildDir --target fermi_phase1 fermi_phase2 fermi_phase3 fermi_phase4 fermi_server fermi_inkling2_ref fermi_inkling2_kernels fermi_inkling2_run -j 16
exit $LASTEXITCODE
