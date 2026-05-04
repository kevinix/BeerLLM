@echo off
chcp 65001 >nul
setlocal enabledelayedexpansion

echo.
echo ################################################################
echo #                                                              #
echo #   BeerLLM 一键训练流水线                                      #
echo #   Qwen3-8B QLoRA on RTX 4080 16GB                            #
echo #                                                              #
echo ################################################################
echo.
echo   开始时间: %date% %time%
echo.

REM ====== 激活虚拟环境 ======
cd /d "%~dp0"
call venv\Scripts\activate.bat
if %errorlevel% neq 0 (
    echo [错误] 虚拟环境激活失败！请先运行 setup_windows.bat
    pause
    exit /b 1
)

REM ====== Step 1: 数据清洗 ======
echo ============================================================
echo [Step 1/4] 数据清洗...
echo ============================================================
python scripts\data_cleaner.py
if %errorlevel% neq 0 (
    echo [错误] 数据清洗失败！
    pause
    exit /b 1
)
echo [OK] 数据清洗完成
echo.

REM ====== Step 2: 生成训练样本 ======
echo ============================================================
echo [Step 2/4] 生成训练样本...
echo ============================================================
python scripts\data_builder.py
if %errorlevel% neq 0 (
    echo [错误] 训练样本生成失败！
    pause
    exit /b 1
)
echo [OK] 训练样本生成完成
echo.

REM ====== Step 3: 复制数据到 LLaMA-Factory ======
echo ============================================================
echo [Step 3/4] 复制数据到 LLaMA-Factory...
echo ============================================================
copy /Y data\training\beer_train.json D:\LLaMA-Factory\data\ >nul
copy /Y data\training\beer_val.json D:\LLaMA-Factory\data\ >nul
copy /Y data\training\beer_test.json D:\LLaMA-Factory\data\ >nul
echo [OK] 训练数据已复制到 D:\LLaMA-Factory\data\
echo.

REM ====== 检查并合并 dataset_info.json ======
echo [INFO] 检查 dataset_info.json...
python -c "import json; d=json.load(open('D:/LLaMA-Factory/data/dataset_info.json','r',encoding='utf-8')); print('beer_train' in d and 'OK' or 'MISSING')" > temp_check.txt
set /p check_result=<temp_check.txt
del temp_check.txt
if "%check_result%"=="MISSING" (
    echo [INFO] 自动合并 dataset_info...
    python -c "import json; d=json.load(open('D:/LLaMA-Factory/data/dataset_info.json','r',encoding='utf-8')); s=json.load(open('dataset_info_补充.json','r',encoding='utf-8')); d.update(s); json.dump(d,open('D:/LLaMA-Factory/data/dataset_info.json','w',encoding='utf-8'),ensure_ascii=False,indent=2); print('OK')"
    echo [OK] dataset_info 已合并
) else (
    echo [OK] dataset_info 已存在，跳过
)
echo.

REM ====== Step 4: 开始训练 ======
echo ============================================================
echo [Step 4/4] 开始 QLoRA 训练...
echo ============================================================
echo   模型: Qwen3-8B
echo   方法: QLoRA 4-bit
echo   数据: %~dp0data\training\
echo   预计耗时: 2-3 小时（约16,000样本 × 3 epochs）
echo.

cd /d D:\LLaMA-Factory
llamafactory-cli train "%~dp0train_config.yaml"

if %errorlevel% neq 0 (
    echo.
    echo [错误] 训练失败！请检查 D:\LLaMA-Factory\output\beerllm-v1\logs\
    pause
    exit /b 1
)

echo.
echo ============================================================
echo   训练完成！
echo   模型保存在: D:\LLaMA-Factory\output\beerllm-v1\
echo ============================================================
echo   结束时间: %date% %time%
echo.
echo   下一步——导出合并模型:
echo     cd D:\LLaMA-Factory
echo     llamafactory-cli export %~dp0export_config.yaml
echo.

pause
