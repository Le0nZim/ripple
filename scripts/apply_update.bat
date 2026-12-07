@echo off
REM =============================================================================
REM RIPPLE in-place updater, second stage. Started by the app after it has
REM installed the new source files (git fast-forward or GitHub ZIP download).
REM Waits for the Java process to exit, rebuilds with quickstart, then relaunches.
REM
REM Usage: apply_update.bat <RIPPLE PID or "">
REM Keep this argument stable: the running (older) RIPPLE starts the newly
REM installed copy of this script. Versions that had a GPU mode also pass
REM "cpu" or "gpu" as a second argument; it is ignored.
REM
REM NOTE: inside ( ... ) blocks cmd.exe treats any unescaped ")" as the end of
REM the block, even inside echo text. Escape parentheses in echo as ^( and ^).
REM Run scripts\lint_batch.py after editing.
REM =============================================================================
setlocal EnableDelayedExpansion

set "PID=%~1"
if not defined RIPPLE_UPDATE_WAIT_SECONDS set "RIPPLE_UPDATE_WAIT_SECONDS=120"
if not defined RIPPLE_UPDATE_SKIP_QUICKSTART set "RIPPLE_UPDATE_SKIP_QUICKSTART=0"
if not defined RIPPLE_UPDATE_SKIP_RELAUNCH set "RIPPLE_UPDATE_SKIP_RELAUNCH=0"

cd /d "%~dp0.."
set "REPO_ROOT=%cd%"
if not exist "tools" mkdir tools
set "LOG=%REPO_ROOT%\tools\ripple-update.log"

echo === RIPPLE update %DATE% %TIME% ===
echo === RIPPLE update %DATE% %TIME% ===>> "%LOG%"
echo Install: "%REPO_ROOT%"
echo Install: "%REPO_ROOT%">> "%LOG%"

if "%PID%"=="" goto wait_done
echo Waiting for RIPPLE to exit...
echo Waiting for RIPPLE to exit...>> "%LOG%"
set WAITED=0

:wait_loop
tasklist /FI "PID eq %PID%" 2>nul | findstr /I /C:" %PID% " >nul 2>&1
if errorlevel 1 goto wait_done
timeout /t 1 /nobreak >nul
set /a WAITED+=1
if !WAITED! GEQ %RIPPLE_UPDATE_WAIT_SECONDS% goto wait_timeout
goto wait_loop

:wait_timeout
echo Timed out waiting for RIPPLE to exit.
echo Timed out waiting for RIPPLE to exit.>> "%LOG%"
goto failed

:wait_done
echo RIPPLE exited.
echo RIPPLE exited.>> "%LOG%"

if "%RIPPLE_UPDATE_SKIP_QUICKSTART%"=="1" goto skip_quickstart

echo Rebuilding RIPPLE...
echo Rebuilding RIPPLE...>> "%LOG%"
set "RIPPLE_FORCE_REBUILD=1"
REM The rebuild deletes target first. If it fails, the build that worked is put back,
REM so RIPPLE still starts and the update can be tried again.
set "PREVIOUS_JAR=%REPO_ROOT%\tools\ripple.jar.previous"
if not exist "%REPO_ROOT%\tools" mkdir "%REPO_ROOT%\tools"
if exist "%REPO_ROOT%\target\ripple.jar" copy /y "%REPO_ROOT%\target\ripple.jar" "%PREVIOUS_JAR%" >nul
call "%REPO_ROOT%\quickstart.bat" --yes --no-launch
if errorlevel 1 goto rebuild_failed
if exist "%PREVIOUS_JAR%" del /q "%PREVIOUS_JAR%"
goto relaunch

:rebuild_failed
if exist "%REPO_ROOT%\target\ripple.jar" goto rebuild_failed_message
if not exist "%PREVIOUS_JAR%" goto rebuild_failed_message
if not exist "%REPO_ROOT%\target" mkdir "%REPO_ROOT%\target"
move /y "%PREVIOUS_JAR%" "%REPO_ROOT%\target\ripple.jar" >nul
echo The previous build was put back.
echo The previous build was put back.>> "%LOG%"
:rebuild_failed_message
echo Rebuild failed. Run quickstart.bat in the RIPPLE folder to see the error.
echo Rebuild failed.>> "%LOG%"
goto failed

:skip_quickstart
echo Skipping quickstart because RIPPLE_UPDATE_SKIP_QUICKSTART=1.
echo Skipping quickstart because RIPPLE_UPDATE_SKIP_QUICKSTART=1.>> "%LOG%"

:relaunch
if "%RIPPLE_UPDATE_SKIP_RELAUNCH%"=="1" goto skip_relaunch
cd /d "%REPO_ROOT%"
if exist "%REPO_ROOT%\RIPPLE.bat" goto relaunch_bat
if exist "%REPO_ROOT%\target\ripple.jar" goto relaunch_jar
echo Update finished but RIPPLE could not be relaunched. Start it with RIPPLE.bat
echo Update finished but RIPPLE could not be relaunched.>> "%LOG%"
goto failed

:relaunch_bat
echo Relaunching RIPPLE...
echo Relaunching RIPPLE...>> "%LOG%"
call "%REPO_ROOT%\RIPPLE.bat"
exit /b %ERRORLEVEL%

:relaunch_jar
echo RIPPLE.bat missing; launching JAR directly.
echo RIPPLE.bat missing; launching JAR directly.>> "%LOG%"
java -jar "%REPO_ROOT%\target\ripple.jar"
exit /b %ERRORLEVEL%

:skip_relaunch
echo Skipping relaunch because RIPPLE_UPDATE_SKIP_RELAUNCH=1.
echo Skipping relaunch because RIPPLE_UPDATE_SKIP_RELAUNCH=1.>> "%LOG%"
exit /b 0

:failed
echo.
echo The update did not finish. Details: "%LOG%"
pause
exit /b 1
