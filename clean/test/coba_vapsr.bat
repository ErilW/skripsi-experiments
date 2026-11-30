@echo off
REM Quick try: VapSR x4 on 11 crops (1 photo) of webcam_4K.
REM Double-click this file. It runs from inside the test\ folder.
cd /d %~dp0
python run_vapsr.py --camera webcam_4K --limit 11
echo.
pause
