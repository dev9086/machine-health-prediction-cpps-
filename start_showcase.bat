@echo off
setlocal
title ROS 2 Virtual Hardware & AI Showcase Launcher

set "REPO_DIR=%~dp0"
if "%REPO_DIR:~-1%"=="\" set "REPO_DIR=%REPO_DIR:~0,-1%"
set "WIN_DB=%REPO_DIR%\data\machine_telemetry.db"
if not exist "%REPO_DIR%\data" mkdir "%REPO_DIR%\data"

echo [1/3] Starting ROS 2 Virtual ESP32 + ML Pipeline in WSL...
start "ROS 2 Virtual ESP32 Backend" cmd /k wsl -e bash -c "tr -d '\r' < ~/ros2_ws/src/machine_temperature_monitor/scripts/run_showcase.sh | bash"

echo [2/3] Starting Streamlit Industrial Dashboard natively on Windows...
set "MACHINE_MONITOR_DB=%WIN_DB%"
start "Streamlit Dashboard (localhost:8501)" /D "%REPO_DIR%" cmd /k python -m streamlit run dashboard\app.py --server.headless true --server.port 8501

echo [3/3] Waiting for http://localhost:8501 to become ready...
powershell -NoProfile -Command "for ($i=0; $i -lt 30; $i++) { try { $r = Invoke-WebRequest -Uri 'http://localhost:8501' -UseBasicParsing -TimeoutSec 2; if ($r.StatusCode -eq 200) { Write-Output 'Dashboard ready!'; exit 0 } } catch {}; Start-Sleep -Seconds 1 }; exit 1"

echo Opening http://localhost:8501 in your browser...
start "" "http://localhost:8501"
echo Showcase is running! Close the two spawned terminal windows when you finish.
pause
