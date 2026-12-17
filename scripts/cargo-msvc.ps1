# Reproducible MSVC build/test wrapper for IBVAP-rs on this machine.
#
# Why this exists: the user-level environment has CC/CXX pointing at MinGW
# (C:\Users\DELL\mingw64\bin\gcc.exe). Native crates built for the MSVC Rust
# target (openh264-sys2, aws-lc-sys, ...) then fail or poison target/ with
# mixed-toolchain objects. This wrapper:
#   1. imports the MSVC x64 environment (vcvars64.bat),
#   2. clears CC / CXX / AR / CFLAGS / CXXFLAGS tool overrides,
#   3. uses a clean target dir (target/msvc by default) so stale MinGW
#      artifacts under target/debug|release are never reused.
#
# Usage (all arguments after the script name go to cargo verbatim):
#   powershell -File scripts\cargo-msvc.ps1 test --workspace --offline
#   powershell -File scripts\cargo-msvc.ps1 clippy --workspace --all-targets -- -D warnings
# Any cargo argument is passed through after the script name.
$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot -Parent
Set-Location $root

$vcvars = $null
foreach ($vs in @(
    'C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat',
    'C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat',
    'C:\Program Files\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat',
    'C:\Program Files\Microsoft Visual Studio\2022\Professional\VC\Auxiliary\Build\vcvars64.bat')) {
    if (Test-Path $vs) { $vcvars = $vs; break }
}
if (-not $vcvars) { throw 'vcvars64.bat not found - install Visual Studio Build Tools (C++ workload).' }

if (-not $env:IBVAP_MSVC_TARGET_DIR) {
    $env:IBVAP_MSVC_TARGET_DIR = Join-Path $root 'target\msvc'
}

# Run cargo inside cmd so vcvars64.bat's environment (PATH to cl.exe/link.exe,
# INCLUDE/LIB) is inherited by the cargo process. CC/CXX/AR are cleared *after*
# vcvars so MinGW overrides cannot leak into cc-rs or cmake.
$quoted = ($args | ForEach-Object { if ($_ -match '[\s"&|<>]') { '"' + ($_ -replace '"', '\"') + '"' } else { $_ } }) -join ' '
$cmd = 'call "{0}" >nul && set "CC=" && set "CXX=" && set "AR=" && set "CFLAGS=" && set "CXXFLAGS=" && set "CARGO_TARGET_DIR={1}" && cargo {2}' -f $vcvars, $env:IBVAP_MSVC_TARGET_DIR, $quoted
& cmd /c $cmd
exit $LASTEXITCODE
