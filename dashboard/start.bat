@echo off
cd /d "%~dp0"
echo Installing dependencies...
pip install -r requirements.txt -q
echo.
echo Starting DRL EMS Dashboard...
echo Open http://localhost:5050 in your browser
echo.
python app.py
pause
