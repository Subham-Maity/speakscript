@echo off
rem Builds dist\SpeakScript\SpeakScript.exe (a folder you can copy or zip).
cd /d "%~dp0"
python -m pip install -r requirements.txt pyinstaller || exit /b 1
python -m PyInstaller --noconfirm --clean --windowed --name SpeakScript ^
  --collect-all faster_whisper --collect-all ctranslate2 --collect-all tkinterdnd2 ^
  --collect-all imageio_ffmpeg --collect-binaries onnxruntime ^
  --exclude-module torch --exclude-module torchvision --exclude-module torchaudio ^
  --exclude-module transformers --exclude-module scipy --exclude-module pandas ^
  --exclude-module matplotlib --exclude-module IPython --exclude-module nvidia ^
  gui.py || exit /b 1
copy /y .env.example dist\SpeakScript\ >nul
echo.
echo Done: dist\SpeakScript\SpeakScript.exe
