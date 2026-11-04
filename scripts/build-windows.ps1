# SPDX-License-Identifier: MIT
[CmdletBinding()]
param(
    [string]$OutputDirectory = (Join-Path $PSScriptRoot '..\build'),
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$Architectures = @('sm_86', 'sm_89', 'sm_100', 'sm_120')
)
$ErrorActionPreference = 'Stop'
if (-not (Get-Command cl.exe -ErrorAction SilentlyContinue)) {
    throw 'Run from an x64 MSVC Developer Command Prompt.'
}
if (-not $env:BOOST_ROOT) { throw 'Set BOOST_ROOT to the directory containing boost\multiprecision\cpp_int.hpp.' }
$sourcePath = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..\src'))
$boostPath = [IO.Path]::GetFullPath($env:BOOST_ROOT)
$outputPath = [IO.Path]::GetFullPath($OutputDirectory)
if (-not (Test-Path -LiteralPath (Join-Path $boostPath 'boost\multiprecision\cpp_int.hpp'))) {
    throw 'BOOST_ROOT does not contain the Boost headers.'
}
$boostVersionText = Get-Content -Raw -LiteralPath (Join-Path $boostPath 'boost\version.hpp')
$boostVersion = [regex]::Match($boostVersionText, '(?m)^#define BOOST_VERSION\s+(\d+)')
if (-not $boostVersion.Success -or [int]$boostVersion.Groups[1].Value -lt 108300) {
    throw 'Boost 1.83 or newer is required.'
}
if ([IO.Path]::GetPathRoot($sourcePath) -ine [IO.Path]::GetPathRoot($boostPath)) {
    throw 'Place Boost on the same drive as the source tree to avoid maintainer-local include paths in binaries.'
}
$sourceUri = [Uri]($sourcePath.TrimEnd('\') + '\')
$boostUri = [Uri]($boostPath.TrimEnd('\') + '\')
$boostRelative = [Uri]::UnescapeDataString($sourceUri.MakeRelativeUri($boostUri).ToString()).Replace('/', '\')
if (-not $boostRelative) { $boostRelative = '.' }
$nvcc = if ($env:NVCC) { $env:NVCC } elseif ($env:CUDA_PATH) { Join-Path $env:CUDA_PATH 'bin\nvcc.exe' } else { 'nvcc.exe' }
New-Item -ItemType Directory -Path $outputPath -Force | Out-Null
Push-Location $sourcePath
try {
    foreach ($arch in $Architectures) {
        if ($arch -notmatch '^sm_[0-9]+$') { throw "Invalid CUDA architecture: $arch" }
        & $nvcc -O3 -std=c++17 --threads 1 "-arch=$arch" --default-stream per-thread `
            -Xcompiler=/utf-8 -Xcompiler=/Zc:preprocessor -Xcompiler=/wd4038 `
            "-I$boostRelative" cuda_backend.cu main.cpp `
            -o (Join-Path $outputPath "CudaPrimeProver_$arch.exe")
        if ($LASTEXITCODE -ne 0) { throw "nvcc failed for $arch" }
    }
} finally { Pop-Location }
