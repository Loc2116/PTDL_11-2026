@echo off
chcp 65001 >nul
cd /d "%~dp0"

netstat -ano | findstr /C:":8501 " | findstr /C:"LISTENING" >nul
if %errorlevel%==0 (
    echo Dashboard dang chay san, dang mo trinh duyet...
    start "" "http://localhost:8501"
    exit /b 0
)

echo Dang khoi dong Streamlit Dashboard...
python -m streamlit run app.py --server.port 8501 --server.headless false
if %errorlevel% neq 0 (
    echo.
    echo [Loi] Khong khoi dong duoc Streamlit. Kiem tra lai Python.
    pause
)
