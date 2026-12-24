@echo off
rem Double-click to start. The first start installs everything into the folder .venv.
setlocal
cd /d "%~dp0"
if exist .venv\ready goto run
set PY=
where py >nul 2>nul && set PY=py -3
if not defined PY where python >nul 2>nul && set PY=python
if not defined PY (
  echo Python was not found. Install Python 3.12 from https://www.python.org/downloads/ and tick "Add python.exe to PATH".
  pause
  exit /b 1
)
echo Installing, this takes a few minutes the first time...
%PY% -m venv .venv || goto failed
.venv\Scripts\python -m pip install --quiet --upgrade pip || goto failed
.venv\Scripts\python -m pip install --quiet -e . || goto failed
rem DirectML runs the network on any graphics card. If it is not available for this Python, the processor is used.
.venv\Scripts\python -m pip install --quiet onnxruntime-directml || .venv\Scripts\python -m pip install --quiet onnxruntime || echo The AI part could not be installed. Everything else works.
echo ok> .venv\ready
:run
if "%DEPTHMIND_CHECK%"=="1" (.venv\Scripts\python -m depthmind --version & exit /b)
.venv\Scripts\python -m depthmind app
pause
exit /b
:failed
echo Installation failed. Check the internet connection and start again.
pause
exit /b 1
