@echo off
cd /d "%~dp0"
python -m pip install -r requirements.txt || goto :error
python train.py || goto :error
python -m streamlit run app.py || goto :error
pause
exit /b 0
:error
echo Something failed. Copy the messages above.
pause
exit /b 1
