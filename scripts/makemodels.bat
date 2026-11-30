@echo off
echo.
echo  TensorRT Model Conversion

@REM Each app's engines are built in that app's venv (scripts\app_venv.bat; TensorRT is the same in both, the engines
@REM do not depend on depthai). It pauses at the end only when run on its own: install.bat sets NOPAUSE.
set APP=%1
set MODE=%2

if "%APP%"=="" (
    echo Usage: %~nx0 APP [rebuild]
    echo   APP      hd_trio, white_space, deep_flow, low_flow, smile, all
    echo   rebuild  build the engines that exist again ^(after a TensorRT upgrade^)
    goto endofscript
)

if /I "%APP%"=="hd_trio"      call :section_hd_trio
if /I "%APP%"=="white_space"  call :section_white_space
if /I "%APP%"=="deep_flow"    call :section_deep_flow
if /I "%APP%"=="low_flow"     call :section_low_flow
if /I "%APP%"=="smile"        call :section_smile
if /I "%APP%"=="all"          call :section_hd_trio
if /I "%APP%"=="all"          call :section_white_space
if /I "%APP%"=="all"          call :section_deep_flow
if /I "%APP%"=="all"          call :section_low_flow
if /I "%APP%"=="all"          call :section_smile

echo.
echo TensorRT conversion complete
goto endofscript

:section_hd_trio
echo.
echo hd_trio
call :venv hd_trio || exit /b 0
call :build "python tools\models\export_rtm_onnx_to_trt.py --onnx data\models\rtmpose-l_384x288_fp16.onnx --output apps\hd_trio\data\models\rtmpose-l_384x288_fp16.trt --opt-batch 3 --max-batch 3"
call :build "python tools\models\export_rtm_onnx_to_trt.py --onnx data\models\rtmpose-m_256x192_fp16.onnx --output apps\hd_trio\data\models\rtmpose-m_256x192_fp16.trt --opt-batch 3 --max-batch 3"
call :build "python tools\models\export_rvm_onnx_to_trt.py --onnx data\models\rvm_mobilenetv3_256x192_fp16.onnx --output apps\hd_trio\data\models\rvm_mobilenetv3_256x192_fp16.trt --opt-batch 3 --max-batch 3"
call :build "python tools\models\export_rvm_onnx_to_trt.py --onnx data\models\rvm_mobilenetv3_384x288_fp16.onnx --output apps\hd_trio\data\models\rvm_mobilenetv3_384x288_fp16.trt --opt-batch 3 --max-batch 3"
call :build "python tools\models\export_rvm_onnx_to_trt.py --onnx data\models\rvm_mobilenetv3_512x384_fp16.onnx --output apps\hd_trio\data\models\rvm_mobilenetv3_512x384_fp16.trt --opt-batch 3 --max-batch 3"
call :build "python tools\models\export_rvm_onnx_to_trt.py --onnx data\models\rvm_mobilenetv3_1024x768_fp16.onnx --output apps\hd_trio\data\models\rvm_mobilenetv3_1024x768_fp16.trt --opt-batch 3 --max-batch 3"

call :build "python tools\models\export_yolo_onnx_to_trt.py --onnx data\models\yolov8n_coco_512x448.onnx --output apps\hd_trio\data\models\yolov8n_coco_512x448.trt --opt-batch 3 --max-batch 3"
exit /b 0

:section_white_space
echo.
echo white_space
call :venv white_space || exit /b 0
call :build "python tools\models\export_rtm_onnx_to_trt.py --onnx data\models\rtmpose-l_384x288_fp16.onnx --output apps\white_space\data\models\rtmpose-l_384x288_fp16.trt --opt-batch 6 --max-batch 8"
call :build "python tools\models\export_rtm_onnx_to_trt.py --onnx data\models\rtmpose-m_256x192_fp16.onnx --output apps\white_space\data\models\rtmpose-m_256x192_fp16.trt --opt-batch 6 --max-batch 8"

call :build "python tools\models\export_yolo_onnx_to_trt.py --onnx data\models\yolov8n_coco_512x448.onnx --output apps\white_space\data\models\yolov8n_coco_512x448.trt --opt-batch 4 --max-batch 4"
exit /b 0

:section_deep_flow
echo.
echo deep_flow
call :venv deep_flow || exit /b 0
call :build "python tools\models\export_rtm_onnx_to_trt.py --onnx data\models\rtmpose-l_384x288_fp16.onnx --output apps\deep_flow\data\models\rtmpose-l_384x288_fp16.trt --opt-batch 1 --max-batch 1"
call :build "python tools\models\export_rtm_onnx_to_trt.py --onnx data\models\rtmpose-m_256x192_fp16.onnx --output apps\deep_flow\data\models\rtmpose-m_256x192_fp16.trt --opt-batch 1 --max-batch 1"

call :build "python tools\models\export_rvm_onnx_to_trt.py --onnx data\models\rvm_mobilenetv3_256x192_fp16.onnx --output apps\deep_flow\data\models\rvm_mobilenetv3_256x192_fp16.trt --opt-batch 1 --max-batch 1"
call :build "python tools\models\export_rvm_onnx_to_trt.py --onnx data\models\rvm_mobilenetv3_384x288_fp16.onnx --output apps\deep_flow\data\models\rvm_mobilenetv3_384x288_fp16.trt --opt-batch 1 --max-batch 1"
call :build "python tools\models\export_rvm_onnx_to_trt.py --onnx data\models\rvm_mobilenetv3_512x384_fp16.onnx --output apps\deep_flow\data\models\rvm_mobilenetv3_512x384_fp16.trt --opt-batch 1 --max-batch 1"
call :build "python tools\models\export_rvm_onnx_to_trt.py --onnx data\models\rvm_mobilenetv3_1024x768_fp16.onnx --output apps\deep_flow\data\models\rvm_mobilenetv3_1024x768_fp16.trt --opt-batch 1 --max-batch 1"

call :build "python tools\models\export_yolo_onnx_to_trt.py --onnx data\models\yolov8n_coco_480x384.onnx --output apps\deep_flow\data\models\yolov8n_coco_480x384.trt --opt-batch 1 --max-batch 1"
call :build "python tools\models\export_yolo_onnx_to_trt.py --onnx data\models\yolov8n_coco_512x416.onnx --output apps\deep_flow\data\models\yolov8n_coco_512x416.trt --opt-batch 1 --max-batch 1"
call :build "python tools\models\export_yolo_onnx_to_trt.py --onnx data\models\yolov8n_coco_640x512.onnx --output apps\deep_flow\data\models\yolov8n_coco_640x512.trt --opt-batch 1 --max-batch 1 --fp16"
exit /b 0

:section_low_flow
echo.
echo low_flow
call :venv low_flow || exit /b 0
call :build "python tools\models\export_rtm_onnx_to_trt.py --onnx data\models\rtmpose-l_384x288_fp16.onnx --output apps\low_flow\data\models\rtmpose-l_384x288_fp16.trt --opt-batch 1 --max-batch 1"
call :build "python tools\models\export_rtm_onnx_to_trt.py --onnx data\models\rtmpose-m_256x192_fp16.onnx --output apps\low_flow\data\models\rtmpose-m_256x192_fp16.trt --opt-batch 1 --max-batch 1"

call :build "python tools\models\export_rvm_onnx_to_trt.py --onnx data\models\rvm_mobilenetv3_256x192_fp16.onnx --output apps\low_flow\data\models\rvm_mobilenetv3_256x192_fp16.trt --opt-batch 1 --max-batch 1"
call :build "python tools\models\export_rvm_onnx_to_trt.py --onnx data\models\rvm_mobilenetv3_384x288_fp16.onnx --output apps\low_flow\data\models\rvm_mobilenetv3_384x288_fp16.trt --opt-batch 1 --max-batch 1"
call :build "python tools\models\export_rvm_onnx_to_trt.py --onnx data\models\rvm_mobilenetv3_512x384_fp16.onnx --output apps\low_flow\data\models\rvm_mobilenetv3_512x384_fp16.trt --opt-batch 1 --max-batch 1"
call :build "python tools\models\export_rvm_onnx_to_trt.py --onnx data\models\rvm_mobilenetv3_1024x768_fp16.onnx --output apps\low_flow\data\models\rvm_mobilenetv3_1024x768_fp16.trt --opt-batch 1 --max-batch 1"

call :build "python tools\models\export_yolo_onnx_to_trt.py --onnx data\models\yolov8n_coco_480x384.onnx --output apps\low_flow\data\models\yolov8n_coco_480x384.trt --opt-batch 1 --max-batch 1"
call :build "python tools\models\export_yolo_onnx_to_trt.py --onnx data\models\yolov8n_coco_512x416.onnx --output apps\low_flow\data\models\yolov8n_coco_512x416.trt --opt-batch 1 --max-batch 1"
call :build "python tools\models\export_yolo_onnx_to_trt.py --onnx data\models\yolov8n_coco_640x512.onnx --output apps\low_flow\data\models\yolov8n_coco_640x512.trt --opt-batch 1 --max-batch 1 --fp16"
exit /b 0

:section_smile
echo.
echo smile
call :venv smile || exit /b 0
call :build "python tools\models\export_face_onnx_to_trt.py --onnx data\models\scrfd_10g_bnkps.onnx --output apps\smile\data\models\scrfd_10g_bnkps.trt --size 640"
call :build "python tools\models\export_face_onnx_to_trt.py --onnx data\models\2d106det.onnx --output apps\smile\data\models\2d106det.trt --size 192 --opt-batch 2 --max-batch 8"
exit /b 0

:venv
call "%~dp0app_venv.bat" %1
if not exist "%~dp0..\%VENV%\Scripts\activate.bat" (
    echo Virtual environment %VENV% not found: run %INSTALL% first.
    exit /b 1
)
call "%~dp0..\%VENV%\Scripts\activate.bat"
exit /b 0

:build
setlocal enabledelayedexpansion
set _ARGS=%~1
set _OUT=
set _PREV=
for %%A in (!_ARGS!) do (
    if "!_PREV!"=="--output" set "_OUT=%%A"
    set "_PREV=%%A"
)
if exist "!_OUT!" if /I not "%MODE%"=="rebuild" (
    echo Skipping !_OUT! - already exists
    endlocal & exit /b 0
)
%~1
if errorlevel 1 (echo Failed: !_OUT!) else (echo Built !_OUT!)
endlocal
exit /b 0

:endofscript
if not defined NOPAUSE pause
exit /b 0