@echo off
REM Setup script for Windows (requires Python 3 with Tkinter, included in the python.org installer).
echo Installing Python libraries...
python -m pip install -r requirements.txt
echo Done. Run the app with: python app.py
pause
