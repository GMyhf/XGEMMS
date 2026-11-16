param(
    [string] $DllPath = 'C:\Users\38359\miniconda3\Lib\site-packages\scipy.libs\libscipy_openblas-64eda39e79589aedb16f58e5547eb599.dll',
    [int] $StartSize = 256,
    [int] $MaxSize = 16384,
    [ValidateSet('leaf', 'outer', 'dag', 'fused-dag')] [string] $Mode = 'fused-dag',
    [string] $LogPath = ''
)

$ErrorActionPreference = 'Continue'
$env:OMP_NUM_THREADS = '8'
$env:OMP_DYNAMIC = 'FALSE'
$env:OPENBLAS_NUM_THREADS = '8'
$exe = Join-Path $PSScriptRoot 'benchmark_sw8.exe'
if (-not $LogPath) {
    $LogPath = Join-Path $PSScriptRoot "benchmark_sw8_${Mode}_results.txt"
}

Set-Location -LiteralPath $PSScriptRoot
Write-Host "Running 8-thread SW/OpenBLAS $Mode sweep from $StartSize^3 through $MaxSize^3"
Write-Host "Results: $LogPath"
& $exe $DllPath $MaxSize $StartSize -1 $Mode | Tee-Object -FilePath $LogPath
$code = $LASTEXITCODE
if ($code -ne 0) {
    "FAIL,process_exit,$code" | Tee-Object -FilePath $LogPath -Append
}
Write-Host "Benchmark exited with code $code. Results: $LogPath"
