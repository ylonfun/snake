@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"
set "PYW=.venv\Scripts\pythonw.exe"
if not exist "%PYW%" (
  echo 没找到 .venv\Scripts\pythonw.exe。
  echo 请先在项目根目录建好虚拟环境并安装依赖，见 README.md。
  pause
  exit /b 1
)
rem 在项目根目录生成（或修复）「猫抓老鼠.lnk」。名字用字符编码写出来，
rem 这样本文件不管被什么编码保存都不会写错字。可以重复运行。
powershell -NoProfile -ExecutionPolicy Bypass -Command "$root=(Get-Location).Path; $name=-join [char[]](0x732B,0x6293,0x8001,0x9F20); $q=[char]34; $lnk=Join-Path $root ($name+'.lnk'); $ws=New-Object -ComObject WScript.Shell; $s=$ws.CreateShortcut($lnk); $s.TargetPath=Join-Path $root '.venv\Scripts\pythonw.exe'; $s.Arguments=$q+(Join-Path $root 'launcher_catmouse.py')+$q; $s.WorkingDirectory=$root; $s.IconLocation=(Join-Path $root '.venv\Scripts\python.exe')+',0'; $s.Description='Cat and mouse 3D launcher'; $s.Save(); Write-Host ('OK: '+$lnk)"
if errorlevel 1 (
  echo.
  echo 创建失败，原因见上面的报错。
  pause
  exit /b 1
)
echo.
echo 快捷方式已创建或修复：%CD%\猫抓老鼠.lnk
echo 双击它即可打开菜单。
rem 用 ping 计时而不是 timeout：timeout 在输入被重定向时会直接报错。
ping -n 7 127.0.0.1 >nul
