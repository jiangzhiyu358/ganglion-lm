@echo off
rem Rebuild the Chinese preprint (two passes for citations and cross-refs).
setlocal
set "XE=xelatex"
where xelatex >nul 2>nul
if errorlevel 1 (
  echo xelatex not found on PATH. Install TeX Live or MiKTeX with ctex/xeCJK.
  exit /b 1
)
"%XE%" -interaction=nonstopmode -halt-on-error main.tex
if errorlevel 1 goto :eof
"%XE%" -interaction=nonstopmode -halt-on-error main.tex
