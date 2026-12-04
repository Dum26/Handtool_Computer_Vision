$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
$pythonExe = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
if (Test-Path $pythonExe) { & $pythonExe server.py } else { python server.py }
