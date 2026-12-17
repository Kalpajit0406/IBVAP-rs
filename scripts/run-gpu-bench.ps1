# GPU bench runner (Dell RTX 3050): ort prebuilts are CUDA-13, so the
# CUDA-13 runtime DLLs (pip: nvidia-cuda-runtime, nvidia-cublas,
# nvidia-cudnn-cu13, nvidia-cufft, nvidia-curand, nvidia-cuda-nvrtc
# installed --target target\cuda13-libs) and TensorRT libs from the
# bundled Python runtime must be on PATH. The TensorRT provider DLL
# itself is copied beside the exe from the bundled runtime's
# onnxruntime\capi (ort download-binaries does not ship it).
# Usage: .\scripts\run-gpu-bench.ps1 <bench args...>
#   $env:IBVAP_EP = 'tensorrt'|'cuda'|'cpu'
$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot -Parent
$dllDirs = Get-ChildItem "$root\target\cuda13-libs" -Recurse -Filter *.dll |
    ForEach-Object DirectoryName | Sort-Object -Unique
$env:PATH = ($dllDirs -join ';') +
    ';F:\IBVAP app\backend\runtime\Lib\site-packages\tensorrt_libs;' + $env:PATH
Get-ChildItem 'F:\IBVAP app\backend\runtime\Lib\site-packages\nvidia' -Directory |
    ForEach-Object {
        $b = Join-Path $_.FullName 'bin'
        if (Test-Path $b) { $env:PATH = "$b;$env:PATH" }
    }
if (-not $env:IBVAP_TRT_CACHE) { $env:IBVAP_TRT_CACHE = "$root\target\trt-cache" }
$exeDir = if (Test-Path "$root\target\msvc\release\ibvap-bench.exe") { "$root\target\msvc\release" } else { "$root\target\release" }
$ortCache = 'C:\Users\DELL\AppData\Local\ort.pyke.io\dfbin\x86_64-pc-windows-msvc\3a0095001aa415a0cb7a56f847bd85764fccd8f20147abedc18994893a49776d'
foreach ($dll in @('onnxruntime_providers_shared.dll', 'onnxruntime_providers_cuda.dll')) {
    if (Test-Path "$ortCache\$dll") { Copy-Item "$ortCache\$dll" "$exeDir\" -Force }
}
Copy-Item 'F:\IBVAP app\backend\runtime\Lib\site-packages\onnxruntime\capi\onnxruntime_providers_tensorrt.dll' `
    "$exeDir\" -Force
& "$exeDir\ibvap-bench.exe" @args
exit $LASTEXITCODE
