@echo off
setlocal
cd /d "%~dp0"
if exist ".venv-koty\Scripts\python.exe" goto deps
where py >nul 2>nul
if errorlevel 1 (python -m venv .venv-koty) else (py -3 -m venv .venv-koty)
if errorlevel 1 goto problem
:deps
".venv-koty\Scripts\python.exe" -c "import tkinter,laspy,lazrs,matplotlib,sklearn,pyproj,requests,scipy,shapely,playwright; from shapely import constrained_delaunay_triangles" >nul 2>nul
if errorlevel 1 ".venv-koty\Scripts\python.exe" -m pip install -r requirements-koty.txt
if errorlevel 1 goto problem
start "" ".venv-koty\Scripts\pythonw.exe" studio.py %*
if not errorlevel 1 exit /b 0
:problem
echo Spustenie zlyhalo. Skontrolujte instalaciu Pythonu 3.11 alebo novsieho a internet.
pause
