@echo off
setlocal
cd /d "%~dp0"

echo === J.A.R.V.I.S. Windows Setup ===

if not exist ".venv\Scripts\python.exe" (
    where py >nul 2>&1
    if %errorlevel%==0 (
        echo Creating virtual environment with py -3.12...
        py -3.12 -m venv .venv
    ) else (
        echo Creating virtual environment with python...
        python -m venv .venv
    )
    if errorlevel 1 (
        echo [ERROR] Failed to create .venv. Please install Python 3.11+ and retry.
        exit /b 1
    )
)

echo Upgrading pip and installing Jarvis dependencies...
".venv\Scripts\python.exe" -m pip install --upgrade pip
".venv\Scripts\python.exe" -m pip install -e ".[dev,stark_lab]"
if errorlevel 1 (
    echo [ERROR] Package installation failed.
    exit /b 1
)

if not exist "config.yaml" (
    copy /Y "config.example.yaml" "config.yaml" >nul
    echo Created config.yaml from config.example.yaml
)
if not exist ".env" (
    copy /Y ".env.example" ".env" >nul
    echo Created .env from .env.example ^(add your free GEMINI_API_KEY for Gemini Live^)
)
if not exist "mcp_servers.json" (
    copy /Y "mcp_servers.example.json" "mcp_servers.json" >nul
    echo Created mcp_servers.json from mcp_servers.example.json
)

echo Downloading offline models ^(openWakeWord, Kokoro, Whisper, Voice ID^)...
".venv\Scripts\python.exe" scripts\setup_models.py

echo Building native Jarvis.exe launcher...
".venv\Scripts\python.exe" scripts\build_launcher.py

echo Building out-of-process DPI-aware UIA helper ^(optional^)...
".venv\Scripts\python.exe" scripts\build_uia_helper.py
if errorlevel 1 echo [WARN] UiaHelper.exe build skipped; Jarvis will fall back to in-process UIA.

echo Running diagnostics...
".venv\Scripts\python.exe" -m jarvis doctor

echo.
echo Setup complete! Add your GEMINI_API_KEY in .env ^(optional for offline mode^), then double-click Jarvis.exe.
endlocal
