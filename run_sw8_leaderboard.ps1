param(
    [string] $DllPath = 'C:\Users\38359\miniconda3\Lib\site-packages\scipy.libs\libscipy_openblas-64eda39e79589aedb16f58e5547eb599.dll',
    [int] $StartSize = 256,
    [int] $MaxSize = 16384,
    [ValidateSet('library', 'leaf', 'outer', 'dag', 'fused-dag', 'flat-compare')] [string] $Mode = 'library',
    [string] $LogPath = ''
)

$ErrorActionPreference = 'Continue'
$env:OMP_NUM_THREADS = '8'
$env:OMP_DYNAMIC = 'FALSE'
$env:OPENBLAS_NUM_THREADS = '8'
$exe = Join-Path $PSScriptRoot 'benchmark_sw8.exe'
if ($Mode -eq 'flat-compare') {
    if (-not $PSBoundParameters.ContainsKey('StartSize')) { $StartSize = 1024 }
    if (-not $PSBoundParameters.ContainsKey('MaxSize')) { $MaxSize = 8192 }
}
if (-not $LogPath) {
    $results = Join-Path $PSScriptRoot 'results'
    New-Item -ItemType Directory -Path $results -Force | Out-Null
    $LogPath = Join-Path $results "benchmark_sw8_${Mode}_results.txt"
}

Set-Location -LiteralPath $PSScriptRoot
& clang++ -std=c++17 -O3 -mavx2 -mfma -fopenmp benchmark_sw8.cpp xgemms.cpp -o $exe
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
Write-Host "Running 8-thread SW/OpenBLAS $Mode sweep from $StartSize^3 through $MaxSize^3"
Write-Host "Results: $LogPath"
& $exe $DllPath $MaxSize $StartSize -1 $Mode | Tee-Object -FilePath $LogPath
$code = $LASTEXITCODE
if ($code -ne 0) {
    "FAIL,process_exit,$code" | Tee-Object -FilePath $LogPath -Append
}
Write-Host "Benchmark exited with code $code. Results: $LogPath"
exit $code
