@echo off
@REM Builds HD player as one folder that runs without the repository or a venv: Python, the packages HD player imports,
@REM ffmpeg and RESEARCH_DATA.md inside, started with hd_player.exe. A new build replaces the folder.
@REM   apps\hd_trio\research\build_hd_player.bat [OUTPUT]     OUTPUT: C:\Developer\DATA\work\matthias\hd_player by default
@REM PyInstaller comes for the build only (uv run --with), on top of hd_trio's venv (scripts\app_venv.bat), which it
@REM leaves as it is.
setlocal
cd /d "%~dp0..\..\.."
set "OUTPUT=%~1"
if "%OUTPUT%"=="" set "OUTPUT=C:\Developer\DATA\work\matthias\hd_player"
set "WORK=%TEMP%\hd_player_build"

where uv >nul 2>nul || (echo uv is needed: scripts\install.bat installs it & exit /b 1)
where ffmpeg >nul 2>nul || (echo ffmpeg is not in PATH: scripts\install.bat installs it & exit /b 1)
call scripts\app_venv.bat hd_trio
if not exist "%VENV%\Scripts\python.exe" (echo Virtual environment %VENV% not found: run %INSTALL% first & exit /b 1)
set "UV_PROJECT_ENVIRONMENT=%VENV%"

if exist "%WORK%" rmdir /s /q "%WORK%"
mkdir "%WORK%"
@REM The commit HD player shows, as the build has no git
git describe --always --dirty --abbrev=12 > "%WORK%\build_commit.txt" || (echo unknown> "%WORK%\build_commit.txt")
@REM The entry point: HD player imports its package relatively
> "%WORK%\hd_player.py" echo from apps.hd_trio.research.hd_player import main
>> "%WORK%\hd_player.py" echo main()

uv run --no-sync --with pyinstaller python -m PyInstaller --noconfirm --clean --onedir --windowed --name hd_player ^
    --distpath "%WORK%\dist" --workpath "%WORK%\build" --specpath "%WORK%" --paths "%CD%" ^
    --add-data "%WORK%\build_commit.txt;apps\hd_trio\research" ^
    --exclude-module torch --exclude-module tensorrt --exclude-module depthai --exclude-module OpenGL ^
    --exclude-module nicegui --exclude-module onnxruntime --exclude-module h5py --exclude-module glfw ^
    "%WORK%\hd_player.py"
if errorlevel 1 (echo The build failed & exit /b 1)

if exist "%OUTPUT%" rmdir /s /q "%OUTPUT%"
if exist "%OUTPUT%" (echo %OUTPUT% is in use: close HD player and build again & exit /b 1)
move "%WORK%\dist\hd_player" "%OUTPUT%" >nul || (echo The build was not moved to %OUTPUT% & exit /b 1)
@REM ffmpeg beside hd_player.exe, where Windows finds a program it starts first: the repository's, else the PATH's
if exist "tools\ffmpeg\bin\ffmpeg.exe" (
    copy /y "tools\ffmpeg\bin\ffmpeg.exe" "%OUTPUT%\" >nul & copy /y "tools\ffmpeg\bin\ffprobe.exe" "%OUTPUT%\" >nul
    goto copied
)
for /f "delims=" %%F in ('where ffmpeg') do (copy /y "%%F" "%OUTPUT%\" >nul & copy /y "%%~dpFffprobe.exe" "%OUTPUT%\" >nul & goto copied)
:copied
copy /y "apps\hd_trio\research\RESEARCH_DATA.md" "%OUTPUT%\" >nul
rmdir /s /q "%WORK%"
echo HD player built in %OUTPUT%
endlocal
