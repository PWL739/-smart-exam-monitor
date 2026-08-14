@echo off
chcp 65001 >nul
title YOLO 考试作弊检测系统
cd /d "%~dp0"

echo ============================================================
echo            YOLO 考试作弊智能检测系统  -  启动中
echo ============================================================
echo.

rem 优先使用已确认可用的系统 Python 3.10
set "PYEXE=%LOCALAPPDATA%\Programs\Python\Python310\python.exe"
if not exist "%PYEXE%" set "PYEXE=python"

echo [1/2] 使用解释器: %PYEXE%
echo [2/2] 启动 Web 服务...
echo.
echo   启动成功后请用浏览器访问:  http://127.0.0.1:5000
echo   默认账号: admin    默认密码: admin123
echo   关闭本窗口即可停止服务。
echo.

"%PYEXE%" app.py

echo.
echo 服务已停止。按任意键退出...
pause >nul
