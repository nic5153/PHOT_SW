@echo off
setlocal EnableDelayedExpansion
rem Start NEON Astro Console with the first Python that can import numpy, scipy and astropy.
rem Override the search with:  set NEON_PYTHON=C:\path\to\python.exe
set "PROJECT_ROOT=%~dp0.."
set "PYTHONPATH=%PROJECT_ROOT%\src"
set "PYTHON_EXE="

if defined NEON_PYTHON call :try "%NEON_PYTHON%"
call :try "D:\Code\Anaconda3\python.exe"
if defined CONDA_PREFIX call :try "%CONDA_PREFIX%\python.exe"
call :try "%USERPROFILE%\anaconda3\envs\neon-astro\python.exe"
call :try "%USERPROFILE%\miniconda3\envs\neon-astro\python.exe"
call :try "%USERPROFILE%\anaconda3\python.exe"
call :try "%USERPROFILE%\miniconda3\python.exe"
call :try "%LOCALAPPDATA%\anaconda3\python.exe"
call :try "%LOCALAPPDATA%\miniconda3\python.exe"
call :try "%ProgramData%\anaconda3\python.exe"
call :try "%ProgramData%\miniconda3\python.exe"
if not defined PYTHON_EXE (
  for /f "delims=" %%P in ('py -3 -c "import sys; print(sys.executable)" 2^>nul') do call :try "%%P"
)
if not defined PYTHON_EXE (
  for /f "delims=" %%P in ('where python 2^>nul') do call :try "%%P"
)

if not defined PYTHON_EXE goto :missing
echo Using Python: %PYTHON_EXE%
"%PYTHON_EXE%" -m neon_photometry serve %*
exit /b %ERRORLEVEL%

:try
if defined PYTHON_EXE exit /b 0
if "%~1"=="" exit /b 0
if not exist "%~1" exit /b 0
"%~1" -c "import numpy, scipy, astropy" >nul 2>&1
if !ERRORLEVEL! EQU 0 set "PYTHON_EXE=%~1"
exit /b 0

:missing
echo.
echo NEON Astro Console could not find a Python with numpy, scipy and astropy installed.
echo.
echo Fix it one of these ways, then run this script again:
echo   1. Conda (recommended):  conda env create -f "%PROJECT_ROOT%\environment.yml"
echo                            conda activate neon-astro
echo   2. Existing Python:      py -3 -m pip install -r "%PROJECT_ROOT%\requirements.txt"
echo   3. Point at a Python that already has them:
echo                            set NEON_PYTHON=C:\path\to\python.exe
echo.
exit /b 1
