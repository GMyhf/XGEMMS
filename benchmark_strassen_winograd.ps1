param(
    [int[]] $Dimensions = @(),
    [ValidateRange(1, 25)] [int] $Depth = 1
)

$ErrorActionPreference = 'Stop'
if ($Dimensions.Count -ne 0 -and $Dimensions.Count -ne 3) {
    throw 'Supply no dimensions for the default sweep, or three positive dimensions using -Dimensions M,N,K.'
}

$scratch = Join-Path $PSScriptRoot ('.winograd-bench-' + [guid]::NewGuid().ToString('N'))
$exe = Join-Path $scratch 'benchmark_strassen_winograd.exe'
New-Item -ItemType Directory -Path $scratch | Out-Null
try {
    $source = Join-Path $PSScriptRoot 'benchmark_strassen_winograd.cpp'
    & clang++ -std=c++17 -O3 -mavx2 -mfma "-DWINOGRAD_DEPTH=$Depth" $source (Join-Path $PSScriptRoot 'xgemms.cpp') -o $exe
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    Write-Output '# clang++ -std=c++17 -O3 -mavx2 -mfma'
    & $exe @Dimensions
    exit $LASTEXITCODE
} finally {
    if (Test-Path -LiteralPath $exe) { Remove-Item -LiteralPath $exe }
    if (-not (Get-ChildItem -LiteralPath $scratch -Force)) { Remove-Item -LiteralPath $scratch }
}
