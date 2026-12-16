@echo off
setlocal
pushd "%~dp0"
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
set "PYTHONPATH="
if defined TORCHTCAD_PYTHON if exist "%TORCHTCAD_PYTHON%" goto installed
if exist ".studio-env\Scripts\python.exe" goto environment
where uv.exe >nul 2>nul
if errorlevel 1 goto standard
uv venv --seed --python 3.12 ".studio-env"
if errorlevel 1 goto failed
goto environment
:standard
where py.exe >nul 2>nul
if errorlevel 1 goto fallback
py -3 -I -m venv ".studio-env"
if errorlevel 1 goto failed
goto environment
:fallback
python -I -m venv ".studio-env"
if errorlevel 1 goto failed
:environment
set "TORCHTCAD_PYTHON=%CD%\.studio-env\Scripts\python.exe"
if exist ".studio-env\.torchtcad-0.2.0" goto installed
echo First launch installs TorchTCAD into this folder.
set "TC_EXTRAS=studio,io"
where nvidia-smi.exe >nul 2>nul
if not errorlevel 1 set "TC_EXTRAS=studio,io,cuda12"
if defined TORCHTCAD_CPU_ONLY set "TC_EXTRAS=studio,io"
"%TORCHTCAD_PYTHON%" -m pip install ".[%TC_EXTRAS%]"
if errorlevel 1 goto failed
echo installed>".studio-env\.torchtcad-0.2.0"
:installed
if /i "%~1"=="--check" goto check
if /i "%~1"=="--no-browser" goto server
echo Starting TorchTCAD Studio. Keep this window open while working. Press Ctrl+C to quit.
"%TORCHTCAD_PYTHON%" -m torchtcad studio --open --port 0
goto done
:server
"%TORCHTCAD_PYTHON%" -m torchtcad studio --port 0
goto done
:check
"%TORCHTCAD_PYTHON%" -m torchtcad doctor
:done
set "TC_EXIT=%ERRORLEVEL%"
popd
exit /b %TC_EXIT%
:failed
echo Setup failed. See README.md for manual installation. Set TORCHTCAD_CPU_ONLY=1 for CPU setup.
if "%~1"=="" pause
popd
exit /b 1
