@echo off
cd /d "%~dp0"

if not exist ".deps\streamlit" (
  echo Installing dashboard dependencies...
  python -m pip install --upgrade --target .deps -r requirements.txt
)

echo Starting Twitter Sentiment dashboard...
python launch_dashboard.py
