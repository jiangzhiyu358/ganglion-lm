@echo off
rem Build weu.dll (portable) and weu_avx2.dll from the same source.
where cl >nul 2>nul || (
  for %%P in (
    "%ProgramFiles(x86)%\Microsoft Visual Studio\2022\BuildTools"
    "%ProgramFiles%\Microsoft Visual Studio\2022\Community"
    "%ProgramFiles%\Microsoft Visual Studio\2022\Professional"
    "%ProgramFiles(x86)%\Microsoft Visual Studio\2019\BuildTools"
  ) do if exist "%%~P\VC\Auxiliary\Build\vcvars64.bat" call "%%~P\VC\Auxiliary\Build\vcvars64.bat" >nul
)
cd /d %~dp0
if not exist obj_scalar mkdir obj_scalar
if not exist obj_avx2 mkdir obj_avx2
cl /nologo /O2 /W3 /openmp /LD weu.c /Fe:weu.dll /Fo:obj_scalar\
if errorlevel 1 exit /b 1
cl /nologo /O2 /W3 /openmp /LD /arch:AVX2 /DWEU_FORCE_AVX2 weu.c /Fe:weu_avx2.dll /Fo:obj_avx2\
if errorlevel 1 exit /b 1
echo BUILD_OK
