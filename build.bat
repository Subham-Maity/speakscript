@echo off
rem Builds dist\SpeakScript\SpeakScript.exe (a folder you can copy or zip).
rem Builds in build\new first, so your .env, session.json and output\ in dist are never deleted.
cd /d "%~dp0"
python -m pip install -r requirements.txt pyinstaller || exit /b 1
python -m PyInstaller --noconfirm --clean --windowed --name SpeakScript --distpath build\new ^
  --collect-all faster_whisper --collect-all ctranslate2 --collect-all tkinterdnd2 ^
  --collect-all imageio_ffmpeg --collect-binaries onnxruntime ^
  --exclude-module torch --exclude-module torchvision --exclude-module torchaudio ^
  --exclude-module transformers --exclude-module scipy --exclude-module pandas ^
  --exclude-module matplotlib --exclude-module IPython --exclude-module nvidia ^
  gui.py || exit /b 1
if not exist dist\SpeakScript mkdir dist\SpeakScript
copy /y build\new\SpeakScript\SpeakScript.exe dist\SpeakScript\ >nul || (
  echo.
  echo SpeakScript is open. Close it and run build.bat again.
  exit /b 1
)
robocopy build\new\SpeakScript\_internal dist\SpeakScript\_internal /MIR /R:1 /W:1 /NFL /NDL /NJH /NJS /NP >nul
if errorlevel 8 (
  echo Could not copy the _internal folder.
  exit /b 1
)
copy /y .env.example dist\SpeakScript\ >nul
echo.
echo Done: dist\SpeakScript\SpeakScript.exe
