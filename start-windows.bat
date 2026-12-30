@echo off
setlocal EnableExtensions DisableDelayedExpansion
set "CHECK="
set "NODOWNLOAD="
:options
if "%~1"=="" goto start
if "%~1"=="--check" goto check
if "%~1"=="--no-download" goto nodownload
echo Supported options: --check --no-download
goto fail
:check
set "CHECK=--check"
shift /1
goto options
:nodownload
set "NODOWNLOAD=--no-download"
shift /1
goto options
:start
chcp 65001 >nul
cd /d "%~dp0"
if errorlevel 1 goto fail
py -3 -IBS -c "import sqlite3,sys; sys.exit(sys.version_info < (3,11))" >nul 2>&1
if errorlevel 1 goto fallback
py -3 -IBS -X utf8 tools\launch_windows.py %CHECK% %NODOWNLOAD%
goto result
:fallback
python -IBS -c "import sqlite3,sys; sys.exit(sys.version_info < (3,11))" >nul 2>&1
if errorlevel 1 goto missing
python -IBS -X utf8 tools\launch_windows.py %CHECK% %NODOWNLOAD%
:result
if errorlevel 1 goto fail
if not errorlevel 0 goto fail
exit /b 0
:missing
type launch\nopython.txt
:fail
if not defined CHECK pause
exit /b 1
