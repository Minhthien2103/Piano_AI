@echo off
setlocal enabledelayedexpansion
echo Starting Pianora Studio (FastAPI)...
cd /d "%~dp0"

set "PY_EXE="
if defined PIANO_AI_PYTHON if exist "%PIANO_AI_PYTHON%" set "PY_EXE=%PIANO_AI_PYTHON%"

if not defined PY_EXE (
  for %%D in ("%USERPROFILE%\anaconda3" "%USERPROFILE%\miniconda3" "%USERPROFILE%\miniforge3" "%USERPROFILE%\mambaforge" "%LOCALAPPDATA%\anaconda3" "%LOCALAPPDATA%\miniconda3" "%ProgramData%\anaconda3" "%ProgramData%\miniconda3") do (
    if not defined PY_EXE if exist "%%~D\envs\project\python.exe" set "PY_EXE=%%~D\envs\project\python.exe"
  )
)

if defined PY_EXE (
  start "" "http://127.0.0.1:8000"
  "%PY_EXE%" -m uvicorn src.app.main:app --host 127.0.0.1 --port 8000
  goto :end
)

where conda >nul 2>nul
if not errorlevel 1 (
  start "" "http://127.0.0.1:8000"
  call conda run -n project --no-capture-output python -m uvicorn src.app.main:app --host 127.0.0.1 --port 8000
  goto :end
)

echo [ERROR] Could not locate the 'project' Conda environment.
echo Set PIANO_AI_PYTHON or activate your Conda environment and run:
echo   python src/app/main.py

:end
pause
