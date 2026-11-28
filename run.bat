@echo off
rem DocuVision AI launcher - works from any folder location.
cd /d "%~dp0"
if not exist "%~dp0venv\Scripts\activate.bat" (
  echo Virtual environment not found at "%~dp0venv". Create it and install requirements.txt first.
  pause
  exit /b 1
)
call "%~dp0venv\Scripts\activate.bat"
start "" "http://localhost:8501"
streamlit run app.py --server.headless true --browser.gatherUsageStats false --server.port 8501
pause
