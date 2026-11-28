@echo off
setlocal EnableExtensions DisableDelayedExpansion
chcp 65001 >nul

rem Python reads interactive paths so CMD never evaluates typed input.
set "PDF2MD_PY_ARGS="
set "PDF2MD_FALLBACK="
set "PDF2MD_FALLBACK_ARGS="
set "PDF2MD_PYTHON=%~dp0.venv\Scripts\python.exe"
call :probe
if not errorlevel 1 goto :run
set "PDF2MD_PYTHON=%~dp0venv\Scripts\python.exe"
call :probe
if not errorlevel 1 goto :run
set "PDF2MD_PYTHON=python"
call :probe
if not errorlevel 1 goto :run
set "PDF2MD_PYTHON=py"
set "PDF2MD_PY_ARGS=-3"
call :probe
if not errorlevel 1 goto :run
if defined PDF2MD_FALLBACK (
    set "PDF2MD_PYTHON=%PDF2MD_FALLBACK%"
    set "PDF2MD_PY_ARGS=%PDF2MD_FALLBACK_ARGS%"
    goto :run
)
echo Python 3.10+ was not found. Install Python, then run this file again.
set "PDF2MD_EXIT=1"
goto :finish

:run
"%PDF2MD_PYTHON%" %PDF2MD_PY_ARGS% -X utf8 -B "%~dp0run_converter.py" %*
set "PDF2MD_EXIT=%ERRORLEVEL%"

:finish
echo.
pause
exit /b %PDF2MD_EXIT%

:probe
"%PDF2MD_PYTHON%" %PDF2MD_PY_ARGS% -c "import sys; sys.exit(sys.version_info < (3, 10))" >nul 2>&1
if errorlevel 1 exit /b 1
if not defined PDF2MD_FALLBACK (
    set "PDF2MD_FALLBACK=%PDF2MD_PYTHON%"
    set "PDF2MD_FALLBACK_ARGS=%PDF2MD_PY_ARGS%"
)
"%PDF2MD_PYTHON%" %PDF2MD_PY_ARGS% -c "import pymupdf; assert tuple(map(int, pymupdf.VersionBind.split('.')[:2])) >= (1, 27)" >nul 2>&1
exit /b %ERRORLEVEL%
