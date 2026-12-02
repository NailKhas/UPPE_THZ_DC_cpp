@echo off
rem Builds preset win2012-msvc (static MKL and CRT, DC profile SINE_Z0) and runs the tests.
rem VSROOT: the Visual Studio folder with VC\Auxiliary\Build\vcvars64.bat; found with vswhere when not set.
rem cmd misreads non-ASCII letters written in a batch file, so such paths come through the environment,
rem e.g. from PowerShell:  $env:VSROOT = '<path>\Microsoft Visual Studio'; cmd /c tools\build_win2012.bat
rem ONEAPI_ROOT: the oneAPI folder (default C:\Program Files (x86)\Intel\oneAPI).
setlocal
rem With a non-ASCII Visual Studio path cl.exe finds mspdbcore.dll only under the UTF-8 code page.
chcp 65001 >nul
if not defined ONEAPI_ROOT set "ONEAPI_ROOT=C:\Program Files (x86)\Intel\oneAPI"
if defined VSROOT goto have_vs
set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
if not exist "%VSWHERE%" goto no_vs
for /f "usebackq delims=" %%i in (`"%VSWHERE%" -latest -products * -property installationPath`) do set "VSROOT=%%i"
:have_vs
if not exist "%VSROOT%\VC\Auxiliary\Build\vcvars64.bat" goto no_vs
call "%VSROOT%\VC\Auxiliary\Build\vcvars64.bat" >nul || exit /b 1
if exist "%ONEAPI_ROOT%\mkl\latest\env\vars.bat" call "%ONEAPI_ROOT%\mkl\latest\env\vars.bat" intel64 >nul
cd /d "%~dp0.."
cmake --preset win2012-msvc || exit /b 1
cmake --build --preset win2012-msvc || exit /b 1
ctest --preset win2012-msvc || exit /b 1
exit /b 0

:no_vs
echo error: Visual Studio not found; set VSROOT to the folder with VC\Auxiliary\Build\vcvars64.bat 1>&2
exit /b 1
