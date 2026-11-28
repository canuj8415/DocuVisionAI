@echo off
rem Compile the Java baseline into java_baseline\out and run it.
rem   build.bat        -> demo run (training + gradient check)
rem   build.bat test   -> self-tests (exit code 1 on failure)
setlocal
cd /d "%~dp0"
if not exist out mkdir out
javac -d out src\main\java\docuvision\*.java || exit /b 1
java -cp out docuvision.Main %*
exit /b %ERRORLEVEL%
