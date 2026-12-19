$ErrorActionPreference = 'Stop'
$root = $PSScriptRoot
$deps = Join-Path $root '.deps'
$build = Join-Path $root 'build'
$dist = Join-Path $root 'dist'
if (!(Test-Path (Join-Path $deps 'include/onnxruntime_cxx_api.h'))) {
    throw 'Run python native/tools/bootstrap_deps.py first.'
}
if (!(Test-Path (Join-Path $root 'models/encoder.onnx'))) {
    throw 'Export the model with native/tools/export_model.py first.'
}
cmake -S $root -B $build -G Ninja -DCMAKE_BUILD_TYPE=Release
if ($LASTEXITCODE -ne 0) { throw 'CMake configuration failed.' }
cmake --build $build --config Release
if ($LASTEXITCODE -ne 0) { throw 'Compilation failed.' }
New-Item -ItemType Directory -Force $dist, (Join-Path $dist 'models'), (Join-Path $dist 'static') | Out-Null
Copy-Item (Join-Path $build 'MolParser.exe') $dist -Force
Copy-Item (Join-Path $root 'models/*') (Join-Path $dist 'models') -Force
$staticSrc = if (Test-Path (Join-Path $root 'static')) { Join-Path $root 'static/*' } else { Join-Path $root '../static/*' }
Copy-Item $staticSrc (Join-Path $dist 'static') -Force
Copy-Item (Join-Path $deps 'onnxruntime/capi/onnxruntime.dll') $dist -Force
Copy-Item (Join-Path $deps 'onnxruntime/capi/onnxruntime_providers_shared.dll') $dist -Force
if (Test-Path (Join-Path $root 'licenses')) {
    Copy-Item (Join-Path $root 'licenses') $dist -Recurse -Force
}
$packPython = $env:MOLPARSER_PACK_PYTHON
if (!$packPython) {
    $localPython = Join-Path $root '../.venv/Scripts/python.exe'
    $packPython = if (Test-Path $localPython) { $localPython } else { 'python' }
}
& $packPython (Join-Path $root 'tools/package_chemistry.py')
if ($LASTEXITCODE -ne 0) { throw 'Chemistry packaging failed.' }
$size = (Get-ChildItem $dist -Recurse -File | Measure-Object Length -Sum).Sum
Write-Host ("Portable distribution: {0:N2} MB" -f ($size / 1000000))
if ($size -ge 200000000) { throw 'Distribution exceeds the 200 MB target.' }
Write-Host "Run $dist/MolParser.exe and open http://127.0.0.1:8001"
