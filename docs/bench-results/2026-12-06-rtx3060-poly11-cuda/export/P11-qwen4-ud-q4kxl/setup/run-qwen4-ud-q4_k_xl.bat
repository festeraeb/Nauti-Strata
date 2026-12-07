@echo off
title PolyStrata qwen4-UD-Q4_K_XL
cd /d "<poly11>\terminal"
"<poly11>\terminal\.venv\Scripts\python.exe" "<poly11>\terminal\serve\server.py" "--engine" "strata" "--config" "<poly11>\terminal\strata-qwen4-ud-q4_k_xl.json" "--port" "8099"
if errorlevel 1 pause
