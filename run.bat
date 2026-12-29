@echo off
cd /d "%~dp0"
if not exist venv py -m venv venv
venv\Scripts\python -m pip install -q faster-whisper numpy sounddevice soundcard
venv\Scripts\python meeting_transcriber.py
pause
