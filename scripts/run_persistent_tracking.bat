@echo off
REM =============================================================================
REM Persistent Tracking Server Management Interface for Windows
REM =============================================================================
REM
REM Windows equivalent of run_persistent_tracking.sh
REM Uses a TCP socket instead of a Unix socket.
REM
REM Supported operations:
REM   start | stop | status | status_json | restart
REM   Every other command (compute_flow, track_seed, track_anchors, load_flow,
REM   clear_cache, clear_memory, optimize_tracks, ping, ...) is forwarded to
REM   send_command.py after making sure the server is running.
REM
REM Environment overrides: SOCKET_HOST, SOCKET_PORT, CONDA_ENV,
REM   LOG_FILE, PID_FILE, SERVER_SCRIPT, SEND_CMD_SCRIPT,
REM   RIPPLE_SERVER_START_TIMEOUT (seconds, default 180)
REM
REM NOTE: inside ( ... ) blocks cmd.exe treats any unescaped ")" as the end of
REM the block, even inside echo text. Escape parentheses in echo as ^( and ^).
REM Run scripts\lint_batch.py after editing.
REM =============================================================================

setlocal EnableDelayedExpansion

set "SCRIPT_DIR=%~dp0"
set "PROJECT_DIR=%SCRIPT_DIR%.."

if not defined SOCKET_HOST set "SOCKET_HOST=127.0.0.1"
if not defined SOCKET_PORT set "SOCKET_PORT=9876"
if not defined SERVER_SCRIPT set "SERVER_SCRIPT=%PROJECT_DIR%\src\main\python\tracking_server.py"
if not defined SEND_CMD_SCRIPT set "SEND_CMD_SCRIPT=%PROJECT_DIR%\src\main\python\send_command.py"
if not defined CONDA_ENV set "CONDA_ENV=ripple-env"
if not defined LOG_FILE set "LOG_FILE=%TEMP%\ripple-env.log"
if not defined PID_FILE set "PID_FILE=%TEMP%\ripple-env.pid"
if not defined RIPPLE_SERVER_START_TIMEOUT set "RIPPLE_SERVER_START_TIMEOUT=180"

set "CONDA_PYTHON="
call :find_conda_python
if not defined CONDA_PYTHON (
    echo [ERROR] Could not find Python in conda environment: %CONDA_ENV%
    echo [ERROR] Run quickstart.bat to create it.
    exit /b 1
)

if "%~1"=="" (
    echo Usage: %~nx0 ^<command^> [args...]
    echo Commands: start, stop, status, status_json, restart, compute_flow, track_seed, ...
    exit /b 1
)

set "COMMAND=%~1"
if /i "%COMMAND%"=="start" goto :cmd_start
if /i "%COMMAND%"=="stop" goto :cmd_stop
if /i "%COMMAND%"=="status" goto :check_status
if /i "%COMMAND%"=="status_json" goto :status_json
if /i "%COMMAND%"=="restart" goto :cmd_restart

REM Any other command: make sure the server is running, then forward it.
call :is_server_running
if errorlevel 1 (
    echo [INFO] Server not running, starting it now...
    call :start_server
    if errorlevel 1 (
        echo [ERROR] Failed to start server
        exit /b 1
    )
)

REM Pass the arguments through unchanged (a for-loop would split paths that
REM contain commas, semicolons, or equals signs).
"%CONDA_PYTHON%" "%SEND_CMD_SCRIPT%" %*
exit /b %errorlevel%

:cmd_start
call :start_server
exit /b %errorlevel%

:cmd_stop
call :stop_server
exit /b %errorlevel%

:cmd_restart
call :stop_server
set "RIPPLE_SKIP_KILL=1"
call :start_server
exit /b %errorlevel%

REM =============================================================================
REM FIND CONDA PYTHON
REM =============================================================================
:find_conda_python
REM Installed RIPPLE (and anyone who sets RIPPLE_PYTHON) brings its own Python: no conda.
if defined RIPPLE_PYTHON if exist "%RIPPLE_PYTHON%" (
    set "CONDA_PYTHON=%RIPPLE_PYTHON%"
    goto :eof
)
REM The launcher activates the environment, so use it wherever conda lives.
if defined CONDA_PREFIX if /i "%CONDA_DEFAULT_ENV%"=="%CONDA_ENV%" if exist "%CONDA_PREFIX%\python.exe" (
    set "CONDA_PYTHON=%CONDA_PREFIX%\python.exe"
    goto :eof
)
for %%B in ("%USERPROFILE%\miniconda3" "%USERPROFILE%\Miniconda3" "%USERPROFILE%\anaconda3" "%USERPROFILE%\Anaconda3" "%USERPROFILE%\miniforge3" "%USERPROFILE%\mambaforge" "%LOCALAPPDATA%\miniconda3" "%LOCALAPPDATA%\anaconda3" "%LOCALAPPDATA%\Continuum\anaconda3" "%PROGRAMDATA%\miniconda3" "%PROGRAMDATA%\anaconda3") do (
    if not defined CONDA_PYTHON if exist "%%~B\envs\%CONDA_ENV%\python.exe" set "CONDA_PYTHON=%%~B\envs\%CONDA_ENV%\python.exe"
)
if defined CONDA_PYTHON goto :eof
if defined CONDA_EXE (
    for %%I in ("%CONDA_EXE%") do set "CONDA_BASE=%%~dpI.."
    if exist "!CONDA_BASE!\envs\%CONDA_ENV%\python.exe" set "CONDA_PYTHON=!CONDA_BASE!\envs\%CONDA_ENV%\python.exe"
)
goto :eof

REM =============================================================================
REM SERVER LIFECYCLE
REM =============================================================================
:start_server
call :is_server_running
if not errorlevel 1 (
    echo [INFO] Server is already running
    exit /b 0
)

REM A server still loading, or one left behind by a crash, would take the port later.
if not defined RIPPLE_SKIP_KILL call :kill_server_processes

echo [INFO] Starting persistent tracking server...
echo [INFO] Using Python: !CONDA_PYTHON!
echo [INFO] Script: !SERVER_SCRIPT!

for %%F in ("%LOG_FILE%") do if not exist "%%~dpF" mkdir "%%~dpF" 2>nul
set "ACTUAL_LOG_FILE=%LOG_FILE%"
del "%LOG_FILE%" "%LOG_FILE%.err" 2>nul
if exist "%LOG_FILE%" set "ACTUAL_LOG_FILE=%LOG_FILE%.%RANDOM%"
if not "!ACTUAL_LOG_FILE!"=="%LOG_FILE%" echo [WARNING] Log file in use, writing to !ACTUAL_LOG_FILE!

REM Start fully detached with PowerShell. Paths are read from environment
REM variables, so spaces, parentheses, or apostrophes in them cannot break the
REM command. The new process id is written to PID_FILE.
del "%PID_FILE%" 2>nul
powershell -NoProfile -ExecutionPolicy Bypass -Command "$q=[char]34; $a=$q+$env:SERVER_SCRIPT+$q+' --tcp-host '+$env:SOCKET_HOST+' --tcp-port '+$env:SOCKET_PORT; $p=Start-Process -FilePath $env:CONDA_PYTHON -ArgumentList $a -RedirectStandardOutput $env:ACTUAL_LOG_FILE -RedirectStandardError ($env:ACTUAL_LOG_FILE+'.err') -WindowStyle Hidden -PassThru; $p.Id" > "%PID_FILE%"
set "SERVER_PID="
if exist "%PID_FILE%" set /p SERVER_PID=<"%PID_FILE%"
if not defined SERVER_PID (
    echo [ERROR] Server failed to start: PowerShell could not launch Python ^(see the message above^)
    exit /b 1
)

REM The first start after an install or reboot can take a minute or more while
REM NumPy and OpenCV load (Windows Defender scans them). Wait patiently, but
REM stop at once if the Python process has exited.
echo [INFO] Waiting for server to start...
set /a WAIT_COUNT=0
:wait_loop
call :is_server_running
if not errorlevel 1 goto :server_started
if defined SERVER_PID (
    tasklist /FI "PID eq !SERVER_PID!" /NH 2>nul | find " !SERVER_PID! " >nul
    if errorlevel 1 goto :server_died
)
if !WAIT_COUNT! geq !RIPPLE_SERVER_START_TIMEOUT! goto :wait_done
ping -n 2 127.0.0.1 >nul
set /a WAIT_COUNT+=1
set /a WAIT_REM=WAIT_COUNT %% 20
if !WAIT_REM!==0 echo [INFO] Still starting. The first start can take a minute while libraries load.
goto :wait_loop

:server_started
echo [SUCCESS] Server started
echo   Host: %SOCKET_HOST%:%SOCKET_PORT%
echo   Logs: !ACTUAL_LOG_FILE!
exit /b 0

:server_died
call :print_server_log
echo [ERROR] Server failed to start: the tracking engine exited during startup ^(see the log lines above^)
exit /b 1

:wait_done
call :print_server_log
echo [ERROR] Server failed to start within the time limit
echo   Check log file: !ACTUAL_LOG_FILE!
exit /b 1

:print_server_log
echo ---- tracking engine log: !ACTUAL_LOG_FILE! ----
if exist "!ACTUAL_LOG_FILE!" type "!ACTUAL_LOG_FILE!"
if exist "!ACTUAL_LOG_FILE!.err" type "!ACTUAL_LOG_FILE!.err"
echo ----
goto :eof

:stop_server
echo [INFO] Stopping server...
call :is_server_running
if not errorlevel 1 (
    "%CONDA_PYTHON%" "%SEND_CMD_SCRIPT%" stop >nul 2>&1
    ping -n 2 127.0.0.1 >nul
)
call :kill_server_processes
echo [SUCCESS] Server stopped
exit /b 0

:kill_server_processes
REM Ends the tracking engines of this account only: another person logged in to
REM this computer has an engine of their own, and an administrator could end it.
REM The engines are found by command line (wmic is no longer available on recent
REM Windows 11 releases, so PowerShell's CIM cmdlets are used) and by their owner.
powershell -NoProfile -ExecutionPolicy Bypass -Command "$me=[Environment]::UserName; $dom=[Environment]::UserDomainName; Get-CimInstance Win32_Process | Where-Object { $_.Name -like 'python*' -and $_.CommandLine -and $_.CommandLine.Contains('tracking_server') } | ForEach-Object { $o=Invoke-CimMethod -InputObject $_ -MethodName GetOwner -ErrorAction SilentlyContinue; if ($o -and $o.User -ieq $me -and (-not $o.Domain -or $o.Domain -ieq $dom)) { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue } }" >nul 2>&1
del "%PID_FILE%" 2>nul
goto :eof

:check_status
call :is_server_running
if errorlevel 1 (
    echo [WARNING] Server is NOT RUNNING
    echo   Use '%~nx0 start' to start the server
    exit /b 1
)
echo [SUCCESS] Server is RUNNING
echo   Host: %SOCKET_HOST%:%SOCKET_PORT%
"%CONDA_PYTHON%" "%SEND_CMD_SCRIPT%" ping >nul 2>&1
if errorlevel 1 (
    echo   Status: Not responding to ping
) else (
    echo   Status: Responding to ping
)
exit /b 0

:status_json
call :is_server_running
if errorlevel 1 (
    echo {"status":"error","message":"Server not running","busy":false}
    exit /b 1
)
REM Output ONLY JSON for programmatic clients
"%CONDA_PYTHON%" "%SEND_CMD_SCRIPT%" status
exit /b %errorlevel%

:is_server_running
REM Exit code 0 when something accepts connections on the server port. Python
REM starts much faster than PowerShell, and this runs before every command.
"%CONDA_PYTHON%" -c "import socket,sys;s=socket.socket();s.settimeout(1);sys.exit(1 if s.connect_ex((sys.argv[1],int(sys.argv[2]))) else 0)" "%SOCKET_HOST%" "%SOCKET_PORT%" >nul 2>&1
exit /b %errorlevel%
