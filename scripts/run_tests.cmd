@echo off
setlocal
set "PROJECT_ROOT=%~dp0.."
set "PYTHONPATH=%PROJECT_ROOT%\src"
set "PYTHON_EXE=D:\Code\Anaconda3\python.exe"
if not exist "%PYTHON_EXE%" set "PYTHON_EXE=python"
"%PYTHON_EXE%" -m unittest discover -s "%PROJECT_ROOT%\tests" -v
