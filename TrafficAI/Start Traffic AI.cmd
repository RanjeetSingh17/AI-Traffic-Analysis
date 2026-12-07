@echo off
setlocal
cd /d "%~dp0"
set "TRAFFIC_PY=.venv\Scripts\python.exe"
if exist "..\..\work\runtime\Scripts\python.exe" (
    set "TRAFFIC_PY=..\..\work\runtime\Scripts\python.exe"
    goto launch
)
if not exist "%TRAFFIC_PY%" (
    python -m venv --system-site-packages .venv
    if errorlevel 1 goto fail
)
"%TRAFFIC_PY%" -m pip install --disable-pip-version-check -r requirements.txt
if errorlevel 1 goto fail
:launch
"%TRAFFIC_PY%" -m streamlit run app.py --server.address 127.0.0.1 --server.headless false
if errorlevel 1 goto fail
exit /b 0
:fail
echo Traffic AI could not start. See the message above.
pause
exit /b 1
