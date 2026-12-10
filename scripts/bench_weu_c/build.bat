@echo off
rem Portable MSVC build: locate vcvars64 if cl is not already on PATH.
where cl >nul 2>nul || (
  for %%P in (
    "%ProgramFiles(x86)%\Microsoft Visual Studio\2022\BuildTools"
    "%ProgramFiles%\Microsoft Visual Studio\2022\Community"
    "%ProgramFiles%\Microsoft Visual Studio\2022\Professional"
    "%ProgramFiles(x86)%\Microsoft Visual Studio\2019\BuildTools"
  ) do if exist "%%~P\VC\Auxiliary\Build\vcvars64.bat" call "%%~P\VC\Auxiliary\Build\vcvars64.bat" >nul
)
cd /d "%~dp0"
cl /nologo /O2 /W3 /openmp bench.c /Fe:bench_weu_c.exe
if errorlevel 1 exit /b 1
bench_weu_c.exe
