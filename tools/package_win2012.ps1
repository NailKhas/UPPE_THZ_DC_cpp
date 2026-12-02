<#
.SYNOPSIS
  Collects the Windows Server 2012 R2 package of the f75-fast run with the DC profile SINE_Z0 up to z = 77 cm.

.DESCRIPTION
  Copies the build of preset win2012-msvc (run tools\build_win2012.bat first) into -OutDir and zips it:
  uppe_thz_dc.exe, vcomp140.dll, N2.dat, O2.dat, test_simulation_smoke.exe and run.bat, resume.bat, selftest.bat.
  The exe links the C runtime and MKL statically: besides KERNEL32.dll it needs only the OpenMP runtime
  vcomp140.dll, which depends on KERNEL32.dll alone and is taken from the Visual Studio redistributables.

.EXAMPLE
  $env:VSROOT = '<path>\Microsoft Visual Studio'
  powershell -ExecutionPolicy Bypass -File tools\package_win2012.ps1
#>
param(
  [string]$BuildDir = (Join-Path $PSScriptRoot '..\build\win2012-msvc'),
  [string]$OutDir = (Join-Path $PSScriptRoot '..\dist\f75-sine-z77'),
  # Visual Studio folder with VC\Redist\MSVC; default: $env:VSROOT, then vswhere.
  [string]$VsRoot = $env:VSROOT
)

$ErrorActionPreference = 'Stop'
$repo = [System.IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..'))
$BuildDir = [System.IO.Path]::GetFullPath($BuildDir)
$OutDir = [System.IO.Path]::GetFullPath($OutDir)

if (-not $VsRoot) {
  $vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
  if ([System.IO.File]::Exists($vswhere)) { $VsRoot = & $vswhere -latest -products * -property installationPath }
}
if (-not $VsRoot) { throw 'Visual Studio not found: set VSROOT or pass -VsRoot' }

# The newest MSVC redistributable with the x64 OpenMP runtime.
$redist = Join-Path $VsRoot 'VC\Redist\MSVC'
$vcomp = [System.IO.Directory]::GetDirectories($redist) |
  Where-Object { [System.IO.Path]::GetFileName($_) -match '^\d+(\.\d+)+$' } |
  Sort-Object { [version][System.IO.Path]::GetFileName($_) } -Descending |
  ForEach-Object { Join-Path $_ 'x64\Microsoft.VC143.OpenMP\vcomp140.dll' } |
  Where-Object { [System.IO.File]::Exists($_) } |
  Select-Object -First 1
if (-not $vcomp) { throw "vcomp140.dll not found under $redist" }

$files = @(
  (Join-Path $BuildDir 'uppe_thz_dc.exe'),
  (Join-Path $BuildDir 'tests\test_simulation_smoke.exe'),
  $vcomp,
  (Join-Path $repo 'data\N2.dat'),
  (Join-Path $repo 'data\O2.dat')
)
foreach ($f in $files) { if (-not [System.IO.File]::Exists($f)) { throw "missing $f" } }

if ([System.IO.Directory]::Exists($OutDir)) { [System.IO.Directory]::Delete($OutDir, $true) }
[void][System.IO.Directory]::CreateDirectory($OutDir)
foreach ($f in $files) { [System.IO.File]::Copy($f, (Join-Path $OutDir ([System.IO.Path]::GetFileName($f)))) }

$args_common = '--z-max 77.01 --kw-z 72,73,74,75,76,77 --kw-format bin --data-dir . --out-dir . --checkpoint ckpt.bin'

$run = @"
@echo off
rem f75-fast: DC = 15*sin((z - 0.27410256473603595)*8*pi/3) kV/cm in the THz stage (z >= 71 cm), run up to z = 77 cm.
rem kw_THz (THz field, res\kw_THz\Z7200.kwb ... Z7700.kwb) at 72, 73, ..., 77 cm; snapshots IS, Fl, Or, Ne, IO
rem every 0.1 cm from 70 cm. res\Imax.dat, Nemax.dat, Energy.dat, Den.dat, DC.dat get a line every step.
rem The run log goes to log.txt. One thread per physical core of both CPUs; see selftest.bat.
rem Ctrl+C once: the run stops after the current step and writes ckpt.bin; continue with resume.bat.
rem Closing the window kills the run without a checkpoint.
cd /d "%~dp0"
if exist ckpt.bin goto have_ckpt
if exist res\Imax.dat goto have_res
uppe_thz_dc.exe $args_common >> log.txt 2>&1
set RC=%ERRORLEVEL%
goto done

:have_ckpt
echo ckpt.bin exists: continue with resume.bat (or delete ckpt.bin and res\ to start over)
exit /b 1

:have_res
echo res\ already has results: delete res\ (and log.txt) to start over
exit /b 1

:done
if "%RC%"=="0" echo Done: z = 77 cm reached.
if "%RC%"=="75" echo Stopped early, checkpoint ckpt.bin written: continue with resume.bat.
if not "%RC%"=="0" if not "%RC%"=="75" echo Error %RC%: see log.txt.
exit /b %RC%
"@

$resume = @"
@echo off
rem Continues the run of run.bat from ckpt.bin; res\*.dat and log.txt are appended to.
cd /d "%~dp0"
if not exist ckpt.bin goto no_ckpt
uppe_thz_dc.exe --resume ckpt.bin $args_common >> log.txt 2>&1
set RC=%ERRORLEVEL%
if "%RC%"=="0" del ckpt.bin
if "%RC%"=="0" echo Done: z = 77 cm reached.
if "%RC%"=="75" echo Stopped early, checkpoint ckpt.bin written: continue with resume.bat.
if not "%RC%"=="0" if not "%RC%"=="75" echo Error %RC%: see log.txt.
exit /b %RC%

:no_ckpt
echo no ckpt.bin: start with run.bat
exit /b 1
"@

$selftest = @"
@echo off
rem Checks the package on this machine before the run: processors and thread placement, then the whole program
rem on a small grid (a few seconds, output in the temp folder).
cd /d "%~dp0"
uppe_thz_dc.exe --threads-info
if errorlevel 1 goto failed
test_simulation_smoke.exe .
if errorlevel 1 goto failed
echo selftest passed
exit /b 0

:failed
echo selftest FAILED
exit /b 1
"@

[System.IO.File]::WriteAllText((Join-Path $OutDir 'run.bat'), ($run -replace "`r?`n", "`r`n"), [System.Text.Encoding]::ASCII)
[System.IO.File]::WriteAllText((Join-Path $OutDir 'resume.bat'), ($resume -replace "`r?`n", "`r`n"), [System.Text.Encoding]::ASCII)
[System.IO.File]::WriteAllText((Join-Path $OutDir 'selftest.bat'), ($selftest -replace "`r?`n", "`r`n"), [System.Text.Encoding]::ASCII)

$zip = "$OutDir.zip"
if ([System.IO.File]::Exists($zip)) { [System.IO.File]::Delete($zip) }
Add-Type -AssemblyName System.IO.Compression.FileSystem
[System.IO.Compression.ZipFile]::CreateFromDirectory($OutDir, $zip, [System.IO.Compression.CompressionLevel]::Optimal, $true)

Write-Host "vcomp140.dll from $vcomp"
Write-Host "package: $OutDir"
Write-Host "zip:     $zip ($([math]::Round((Get-Item -LiteralPath $zip).Length / 1MB, 1)) MB)"
