@echo off
chcp 65001 >nul
cd /d "%~dp0"
if exist "%USERPROFILE%\.venvs\newAlphaGPT\Scripts\streamlit.exe" (
    "%USERPROFILE%\.venvs\newAlphaGPT\Scripts\streamlit.exe" run core_platform\dashboard\app.py --server.port 8501
) else if exist ".venv\Scripts\streamlit.exe" (
    ".venv\Scripts\streamlit.exe" run core_platform\dashboard\app.py --server.port 8501
) else (
    echo [错误] 未找到 Python 虚拟环境，请先安装 requirements.txt。
    pause
)
