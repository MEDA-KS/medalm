@echo off
rem MedaLM - double-click to chat with your trained brain.
rem Tip: you can also pass a file, e.g.  chat.bat data/gpt_v2_ft.pt
cd /d "%~dp0"
python -m brain chat %*
pause
