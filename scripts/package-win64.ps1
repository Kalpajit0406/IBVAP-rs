# Package IBVAP-rs for Windows x64 (`dist/ibvap-win64/` + `dist/ibvap-rs-win64.zip`)
param(
    [switch]$SkipBuild,
    [switch]$MigrateData,
    # Folder holding prebuilt release ibvap-*.exe (default: target\msvc\release).
    # Set this when target\msvc is not writable by the current user and the
    # binaries were built into a fresh IBVAP_MSVC_TARGET_DIR.
    [string]$BinDir = "",
    [switch]$SkipZip
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
$DistDir = Join-Path $RepoRoot "dist\ibvap-win64"
$ZipPath = Join-Path $RepoRoot "dist\ibvap-rs-win64.zip"
if (-not $BinDir) { $BinDir = Join-Path $RepoRoot "target\msvc\release" }

$OrtLib = "C:\Users\DELL\AppData\Local\ort.pyke.io\dfbin\x86_64-pc-windows-msvc\3a0095001aa415a0cb7a56f847bd85764fccd8f20147abedc18994893a49776d"
if (Test-Path $OrtLib) {
    $env:ORT_LIB_LOCATION = $OrtLib
}
$env:RUSTFLAGS = "-l DirectML -l D3D12 -l DXGI -l DXCORE -l dxguid"
$env:CARGO_PROFILE_DEV_DEBUG = "0"
$env:CARGO_INCREMENTAL = "0"

if (-not $SkipBuild) {
    Write-Host "Building release binaries (ibvap-server + ibvap-client)..." -ForegroundColor Cyan
    & "$PSScriptRoot\cargo-msvc.ps1" build --release -p ibvap-server --features "cuda,tensorrt" --offline
    if ($LASTEXITCODE -ne 0) { throw "ibvap-server build failed" }
    & "$PSScriptRoot\cargo-msvc.ps1" build --release -p ibvap-client --offline
    if ($LASTEXITCODE -ne 0) { throw "ibvap-client build failed" }
    Write-Host "Building release ibvap-overlay (click-through screen overlay)..." -ForegroundColor Cyan
    & "$PSScriptRoot\cargo-msvc.ps1" build --release -p ibvap-overlay --offline
    if ($LASTEXITCODE -ne 0) { throw "ibvap-overlay build failed" }
    Write-Host "Building release ibvap-bench..." -ForegroundColor Cyan
    & "$PSScriptRoot\cargo-msvc.ps1" build --release -p ibvap-bench --features "cuda,tensorrt" --offline
    if ($LASTEXITCODE -ne 0) { throw "ibvap-bench build failed" }
}

# Build into a fresh staging folder first: an existing dist folder created by
# another account can be overwritten but not deleted (Windows ACLs), so the
# final sync below falls back to copying over it.
$FinalDir = $DistDir
$StageDir = Join-Path $RepoRoot ("dist\_stage-" + $PID)
if (Test-Path $StageDir) { Remove-Item -Recurse -Force $StageDir }
New-Item -ItemType Directory -Force $StageDir | Out-Null
$DistDir = $StageDir

# Binaries
foreach ($exe in @("ibvap-server.exe", "ibvap-client.exe")) {
    $p = Join-Path $BinDir $exe
    if (-not (Test-Path $p)) { throw "required binary not found: $p" }
    Copy-Item $p $DistDir -Force
}
foreach ($exe in @("ibvap-overlay.exe", "ibvap-bench.exe")) {
    $p = Join-Path $BinDir $exe
    if (Test-Path $p) { Copy-Item $p $DistDir -Force }
    else { Write-Host "WARNING: $exe not found in $BinDir; bundle will omit it" -ForegroundColor Yellow }
}

# Models
$ModelsDst = Join-Path $DistDir "models"
New-Item -ItemType Directory -Force $ModelsDst | Out-Null
Copy-Item (Join-Path $RepoRoot "models\*") $ModelsDst -Recurse -Force

# Config (prefer repo config.yaml, else source app config.yaml)
$CfgSrc = Join-Path $RepoRoot "config.yaml"
if (-not (Test-Path $CfgSrc)) {
    $AltCfg = "F:\IBVAP app\backend\app\config.yaml"
    if (Test-Path $AltCfg) { $CfgSrc = $AltCfg }
}
if (Test-Path $CfgSrc) {
    Copy-Item $CfgSrc (Join-Path $DistDir "config.yaml") -Force
}

# Runtime ORT / CUDA-13 / TensorRT DLLs
if (Test-Path $OrtLib) {
    Get-ChildItem $OrtLib -Filter "*.dll" | ForEach-Object {
        Copy-Item $_.FullName $DistDir -Force
    }
}
$Cuda13 = Join-Path $RepoRoot "target\cuda13-libs"
if (Test-Path $Cuda13) {
    Get-ChildItem $Cuda13 -Recurse -Filter "*.dll" | ForEach-Object {
        Copy-Item $_.FullName $DistDir -Force
    }
}
$OrtTrt = "F:\IBVAP app\backend\runtime\Lib\site-packages\onnxruntime\capi\onnxruntime_providers_tensorrt.dll"
if (Test-Path $OrtTrt) {
    Copy-Item $OrtTrt $DistDir -Force
}
$TrtLibs = "F:\IBVAP app\backend\runtime\Lib\site-packages\tensorrt_libs"
if (Test-Path $TrtLibs) {
    foreach ($dll in @("nvinfer_10.dll", "nvinfer_plugin_10.dll", "nvinfer_builder_resource_10.dll", "nvonnxparser_10.dll")) {
        $p = Join-Path $TrtLibs $dll
        if (Test-Path $p) { Copy-Item $p $DistDir -Force }
    }
}

# Optional non-destructive migration of Python app data -> bundle data/
$DataDst = Join-Path $DistDir "data"
New-Item -ItemType Directory -Force $DataDst | Out-Null
$PyData = "F:\IBVAP app\backend\app\data"
if ($MigrateData -and (Test-Path $PyData)) {
    Write-Host "Copying data/ non-destructively from $PyData ..." -ForegroundColor Yellow
    Copy-Item "$PyData\*" $DataDst -Recurse -Force -Exclude "*.pyc","__pycache__"
}

# Drop helper README
@"
IBVAP-rs Windows x64 Portable Bundle
====================================
1. Launch desktop UI + auto-start local server:
   ibvap-client.exe

2. Or launch headless server directly:
   ibvap-server.exe --port 8090 --https-port 8443

3. Click-through screen overlay (detect over the desktop / a video playing underneath):
   ibvap-overlay.exe                     (whole primary monitor)
   ibvap-overlay.exe --region 200,120,1280,720 --fps 12
   or: ibvap-server.exe --mode screen --surface overlay --monitor 1

4. Install as Windows Service (Admin PowerShell):
   sc.exe create IBVAPServer binPath= "`"$PWD\ibvap-server.exe`" --service" start= auto

Licence Note: models/face/ uses InsightFace buffalo_l weights (non-commercial research only).
"@ | Set-Content (Join-Path $DistDir "README.txt") -Encoding UTF8

# Publish the staged bundle to dist\ibvap-win64.
$clean = $false
if (Test-Path $FinalDir) {
    try { Remove-Item -Recurse -Force $FinalDir -ErrorAction Stop; $clean = $true } catch { $clean = $false }
}
if ($clean) {
    Move-Item $StageDir $FinalDir
} else {
    Write-Host "existing $FinalDir is not fully deletable by this user; copying files over it" -ForegroundColor Yellow
    New-Item -ItemType Directory -Force $FinalDir | Out-Null
    Copy-Item "$StageDir\*" $FinalDir -Recurse -Force
    try { Remove-Item -Recurse -Force $StageDir -ErrorAction Stop } catch { Write-Host "could not remove stage $StageDir" -ForegroundColor Yellow }
}
$DistDir = $FinalDir

if (-not $SkipZip) {
    # Compress to a temp file, then copy over the old zip (works even when the
    # previous zip cannot be deleted).
    $TmpZip = Join-Path $env:TEMP ("ibvap-rs-win64-" + $PID + ".zip")
    if (Test-Path $TmpZip) { Remove-Item -Force $TmpZip }
    Compress-Archive -Path "$DistDir\*" -DestinationPath $TmpZip -CompressionLevel Optimal
    [System.IO.File]::Copy($TmpZip, $ZipPath, $true)
    Remove-Item -Force $TmpZip
    Write-Host "Packaged portable bundle at $DistDir and $ZipPath" -ForegroundColor Green
} else {
    Write-Host "Packaged portable folder at $DistDir (zip skipped)" -ForegroundColor Green
}
