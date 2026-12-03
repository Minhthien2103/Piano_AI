@echo off
setlocal enabledelayedexpansion
echo Creating HOMR GPU Conda Environment (homr_env)...

set "CONDA_BIN="
if defined CONDA_EXE if exist "%CONDA_EXE%" set "CONDA_BIN=%CONDA_EXE%"

if not defined CONDA_BIN (
  for /f "delims=" %%C in ('where conda.exe 2^>nul') do (
    if not defined CONDA_BIN set "CONDA_BIN=%%C"
  )
)

if not defined CONDA_BIN (
  for %%D in ("%USERPROFILE%\anaconda3" "%USERPROFILE%\miniconda3" "%USERPROFILE%\miniforge3" "%USERPROFILE%\mambaforge" "%LOCALAPPDATA%\anaconda3" "%LOCALAPPDATA%\miniconda3" "%ProgramData%\anaconda3" "%ProgramData%\miniconda3") do (
    if not defined CONDA_BIN if exist "%%~D\Scripts\conda.exe" set "CONDA_BIN=%%~D\Scripts\conda.exe"
  )
)

if not defined CONDA_BIN (
  echo [ERROR] Could not find conda.exe. Open Anaconda/Miniconda Prompt and retry, or set CONDA_EXE.
  pause
  exit /b 1
)

call "%CONDA_BIN%" create -n homr_env python=3.11 -y
if errorlevel 1 (
  echo [ERROR] Failed to create homr_env.
  pause
  exit /b 1
)

echo Installing homr[cuda] with NVIDIA CUDA ONNX Runtime...
call "%CONDA_BIN%" run -n homr_env --no-capture-output pip install "homr[cuda]"
if errorlevel 1 (
  echo [ERROR] Failed to install homr[cuda].
  pause
  exit /b 1
)

echo Downloading pretrained FP16 GPU models for HOMR...
call "%CONDA_BIN%" run -n homr_env --no-capture-output homr --init
if errorlevel 1 (
  echo [WARNING] homr --init returned a non-zero exit code. Check GPU/network status above.
)

pause
