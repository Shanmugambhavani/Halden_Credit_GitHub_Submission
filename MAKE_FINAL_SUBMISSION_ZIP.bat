@echo off
setlocal EnableExtensions
cd /d "%~dp0"
echo.
echo HALDEN CREDIT - BUILD FINAL ZIP FROM YOUR CURRENT WORK
if not exist "run_live.py" (
  echo ERROR: Copy this BAT file into your existing Halden_Credit_Project folder.
  goto failed
)
if not exist "results\llm_eval40_metrics.json" (
  echo ERROR: Your real Gemini evaluation is missing here.
  goto failed
)
if not exist "gate_evidence.md" (
  echo ERROR: gate_evidence.md is missing here.
  goto failed
)
if not exist "results\security_summary.json" (
  echo ERROR: Your security_summary.json is missing here.
  goto failed
)
if not exist "mlruns" (
  echo ERROR: Your MLflow tracking folder is missing here.
  goto failed
)
set "STAGE=%TEMP%\HaldenZip_%RANDOM%_%RANDOM%"
set "ZIPFILE=%CD%\..\Halden_Credit_FINAL_Submission.zip"
mkdir "%STAGE%\Halden_Credit_Project" >nul 2>nul
if errorlevel 1 goto failed
robocopy "%CD%" "%STAGE%\Halden_Credit_Project" /E /R:1 /W:1 /NFL /NDL /NJH /NJS /XD .venv .git __pycache__ .pytest_cache .ipynb_checkpoints /XF .env .env.local *.key *.pem *.pyc MANIFEST_SHA256.txt Halden_Credit_FINAL_Submission.zip >nul
if errorlevel 8 goto copyfailed
powershell.exe -NoProfile -ExecutionPolicy Bypass -Command "Compress-Archive -LiteralPath '%STAGE%\Halden_Credit_Project' -DestinationPath '%ZIPFILE%' -CompressionLevel Optimal -Force"
if errorlevel 1 goto copyfailed
if not exist "%ZIPFILE%" goto copyfailed
rd /s /q "%STAGE%" >nul 2>nul
echo.
echo SUCCESS: Created Halden_Credit_FINAL_Submission.zip
echo In folder: %CD%\..
echo This ZIP includes your actual local Gemini and MLflow results.
echo The ZIP does NOT include .venv or .env/API key files.
echo Upload to a PRIVATE GitHub repo after checking ZIP contents.
echo.
pause
exit /b 0
:copyfailed
echo ERROR: Could not create the ZIP.
if defined STAGE rd /s /q "%STAGE%" >nul 2>nul
:failed
echo No ZIP created. Check the message above.
pause
exit /b 1
