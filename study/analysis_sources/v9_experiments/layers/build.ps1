$ErrorActionPreference='Stop'
Set-Location $PSScriptRoot
$env:ZIG_GLOBAL_CACHE_DIR=Join-Path $PSScriptRoot 'global'
$env:ZIG_LOCAL_CACHE_DIR=Join-Path $PSScriptRoot 'local'
$env:TEMP=$PSScriptRoot
$env:TMP=$PSScriptRoot
$compiler = Get-Command -Name 'zig' -CommandType Application -ErrorAction Stop
& $compiler.Source cc -O3 -ffp-contract=off -shared -std=c11 grid.c -o grid.dll
if($LASTEXITCODE -ne 0){throw 'Compile failed'}
