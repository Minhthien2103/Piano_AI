@echo off
echo Starting Piano AI Studio (FastAPI)...
cd /d "%~dp0"
start "" "http://127.0.0.1:8000"
C:\Users\Lenovo\anaconda3\envs\project\python.exe -m uvicorn src.app.main:app --host 127.0.0.1 --port 8000
pause
