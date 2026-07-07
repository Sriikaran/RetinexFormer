@echo off
call G:\Programs\Miniconda3\condabin\conda.bat activate retinexformer
python "%~dp0run_inference.py" %*
