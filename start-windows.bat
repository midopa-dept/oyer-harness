@echo off
setlocal EnableExtensions DisableDelayedExpansion
chcp 65001 >nul
cd /d "%~dp0"
if errorlevel 1 goto fail
py -3 -IBS -c "import sqlite3,sys; sys.exit(sys.version_info < (3,11))" >nul 2>&1
if errorlevel 1 goto fallback
py -3 -IBS -X utf8 tools\launch_windows.py
goto result
:fallback
python -IBS -c "import sqlite3,sys; sys.exit(sys.version_info < (3,11))" >nul 2>&1
if errorlevel 1 goto missing
python -IBS -X utf8 tools\launch_windows.py
:result
if errorlevel 1 goto fail
if not errorlevel 0 goto fail
exit /b 0
:missing
type launch\nopython.txt
:fail
pause
exit /b 1
